// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cerrno>
#include <cstring>
#include <memory>
#include <utility>

#include <dav1d/dav1d.h>

#include "common/logging.h"
#include "video_core/host1x/av1_decoder.h"
#include "video_core/host1x/ffmpeg.h"

extern "C" {
#include <libavutil/imgutils.h>
}

namespace Tegra::Host1x {

namespace {

// Main profile, which Switch 2 movies use: 4:2:0 or monochrome, 8 or 10 bits.
AVPixelFormat PixelFormat(const Dav1dPictureParameters& p) {
    if (p.layout == DAV1D_PIXEL_LAYOUT_I420) {
        return p.bpc == 8 ? AV_PIX_FMT_YUV420P : p.bpc == 10 ? AV_PIX_FMT_YUV420P10 : AV_PIX_FMT_NONE;
    }
    if (p.layout == DAV1D_PIXEL_LAYOUT_I400) {
        return p.bpc == 8 ? AV_PIX_FMT_GRAY8 : p.bpc == 10 ? AV_PIX_FMT_GRAY10 : AV_PIX_FMT_NONE;
    }
    return AV_PIX_FMT_NONE;
}

// Copies a picture to an FFmpeg frame, which Nx2VideoDecoder::Render converts.
std::shared_ptr<FFmpeg::Frame> ToFrame(const Dav1dPicture& picture) {
    const AVPixelFormat format = PixelFormat(picture.p);
    if (format == AV_PIX_FMT_NONE) {
        LOG_ERROR(HW_GPU, "nx2 video: unsupported AV1 picture, layout {} with {} bits",
                  static_cast<int>(picture.p.layout), picture.p.bpc);
        return nullptr;
    }
    auto frame = std::make_shared<FFmpeg::Frame>();
    AVFrame* const f = frame->GetFrame();
    f->format = format;
    f->width = picture.p.w;
    f->height = picture.p.h;
    f->colorspace = static_cast<AVColorSpace>(picture.seq_hdr->mtrx); // both as in H.273
    f->color_range = picture.seq_hdr->color_range ? AVCOL_RANGE_JPEG : AVCOL_RANGE_MPEG;
    if (av_frame_get_buffer(f, 0) < 0) {
        return nullptr;
    }
    const u8* planes[4]{static_cast<const u8*>(picture.data[0]),
                        static_cast<const u8*>(picture.data[1]),
                        static_cast<const u8*>(picture.data[2]), nullptr};
    const int strides[4]{static_cast<int>(picture.stride[0]), static_cast<int>(picture.stride[1]),
                         static_cast<int>(picture.stride[1]), 0};
    av_image_copy(f->data, f->linesize, planes, strides, format, f->width, f->height);
    return frame;
}

} // Anonymous namespace

Av1Decoder::Av1Decoder(bool ahead_) : ahead{ahead_} {
    Dav1dSettings settings;
    dav1d_default_settings(&settings);
    // 1: a picture comes out with the packet that completes it, as with FFmpeg's slice threads.
    // 0: dav1d decodes several frames at once, as many as its threads allow.
    settings.max_frame_delay = ahead ? 0 : 1;
    settings.all_layers = 0;
    settings.logger.callback = nullptr;
    if (const int result = dav1d_open(&context, &settings); result < 0) {
        LOG_ERROR(HW_GPU, "nx2 video: dav1d failed to open ({})", result);
        context = nullptr;
        return;
    }
    LOG_INFO(HW_GPU, "nx2 video: AV1 decoder open (dav1d {})", dav1d_version());
}

Av1Decoder::~Av1Decoder() {
    if (context != nullptr) {
        dav1d_close(&context);
    }
}

void Av1Decoder::Decode(std::span<const u8> data, u64 pts, std::vector<Nx2Picture>& pictures) {
    Dav1dData packet{};
    u8* const bytes = dav1d_data_create(&packet, data.size());
    if (bytes == nullptr) {
        return;
    }
    std::memcpy(bytes, data.data(), data.size());
    packet.m.timestamp = static_cast<s64>(pts);
    if (ahead) {
        // One request for a picture per packet: a second one in a row makes dav1d finish every
        // frame it holds, one after the other.
        do {
            const int sent = dav1d_send_data(context, &packet);
            if (sent < 0 && sent != DAV1D_ERR(EAGAIN)) {
                LOG_ERROR(HW_GPU, "nx2 video: dav1d refused a packet of {} bytes ({})", data.size(),
                          sent);
                dav1d_data_unref(&packet);
                return;
            }
            if (const int got = ReceiveOne(pictures); got < 0 && got != DAV1D_ERR(EAGAIN)) {
                dav1d_data_unref(&packet);
                return;
            }
        } while (packet.sz > 0);
        return;
    }
    int result = dav1d_send_data(context, &packet);
    if (result == DAV1D_ERR(EAGAIN)) {
        // Pictures have to be taken out first.
        Receive(pictures);
        result = dav1d_send_data(context, &packet);
    }
    if (result < 0) {
        LOG_ERROR(HW_GPU, "nx2 video: dav1d refused a packet of {} bytes ({})", data.size(), result);
        dav1d_data_unref(&packet);
    }
    Receive(pictures);
}

void Av1Decoder::Receive(std::vector<Nx2Picture>& pictures) {
    while (ReceiveOne(pictures) >= 0) {
    }
}

int Av1Decoder::ReceiveOne(std::vector<Nx2Picture>& pictures) {
    Dav1dPicture picture{};
    if (const int result = dav1d_get_picture(context, &picture); result < 0) {
        if (result != DAV1D_ERR(EAGAIN)) {
            LOG_ERROR(HW_GPU, "nx2 video: dav1d failed to decode a frame ({})", result);
        }
        return result;
    }
    if (auto frame = ToFrame(picture)) {
        pictures.push_back({static_cast<u32>(picture.p.w), static_cast<u32>(picture.p.h),
                            static_cast<u64>(picture.m.timestamp), std::move(frame)});
    }
    dav1d_picture_unref(&picture);
    return 0;
}

void Av1Decoder::Drain(std::vector<Nx2Picture>& pictures) {
    // The first request after a packet can come back empty before dav1d starts to drain.
    Receive(pictures);
    if (ahead) {
        Receive(pictures);
    }
}

void Av1Decoder::Reset() {
    dav1d_flush(context);
}

} // namespace Tegra::Host1x
