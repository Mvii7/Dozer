// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Based on Lichii's NVIDIA DLSS panel.

#include "common/httplib.h"

#ifdef YUZU_BUNDLED_OPENSSL
#include <openssl/cert.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QEventLoop>
#include <QFutureWatcher>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QPlainTextEdit>
#include <QProgressDialog>
#include <QPushButton>
#include <QStringList>
#include <QTimer>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrent/QtConcurrentRun>
#include <fmt/format.h>
#include <zlib.h>

#include "common/common_types.h"
#include "common/fs/fs_util.h"
#include "common/logging.h"
#include "video_core/vulkan_common/streamline.h"
#include "yuzu/configuration/nvidia_dlss_panel.h"

namespace {

namespace Streamline = Vulkan::Streamline;

constexpr const char* RELEASE_VERSION = "2.14.16";
constexpr const char* ZIP_HOST = "https://github.com";
constexpr const char* ZIP_PATH =
    "/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip";
constexpr const char* BIN_DIR = "bin/x64/";
constexpr const char* STREAMLINE_LICENSE_ENTRY = "license.txt";
constexpr const char* DLSS_LICENSE_ENTRY = "bin/x64/nvngx_dlss.license.txt";

u16 U16(const std::string& data, size_t at) {
    return static_cast<u16>(static_cast<u8>(data[at]) | static_cast<u8>(data[at + 1]) << 8);
}

u32 U32(const std::string& data, size_t at) {
    return static_cast<u32>(U16(data, at)) | static_cast<u32>(U16(data, at + 2)) << 16;
}

u64 U64(const std::string& data, size_t at) {
    return static_cast<u64>(U32(data, at)) | static_cast<u64>(U32(data, at + 4)) << 32;
}

struct ZipEntry {
    u16 method{};
    u32 crc{};
    u64 compressed{};
    u64 size{};
    u64 offset{};
};

/// Reads single files out of a zip on a web server with range requests, so only the files
/// needed are downloaded (about 32 MB of the 276 MB release).
class RemoteZip {
public:
    /// Follows GitHub's redirect to the file's (short-lived) download address.
    bool Resolve() {
        host = ZIP_HOST;
        path = ZIP_PATH;
        for (int redirect = 0; redirect < 5; ++redirect) {
            const auto result = MakeClient()->Get(path, httplib::Headers{{"Range", "bytes=0-0"}});
            if (!result) {
                error = httplib::to_string(result.error());
                return false;
            }
            if (result->status == 206) {
                // "bytes 0-0/<size>"; the server doesn't take "last N bytes" ranges.
                const std::string range = result->get_header_value("Content-Range");
                const size_t slash = range.rfind('/');
                zip_size = slash == std::string::npos
                               ? 0
                               : std::strtoull(range.c_str() + slash + 1, nullptr, 10);
                if (zip_size == 0) {
                    error = "no file size";
                    return false;
                }
                return true;
            }
            const std::string location = result->get_header_value("Location");
            const size_t scheme = location.find("://");
            const size_t slash =
                scheme == std::string::npos ? std::string::npos : location.find('/', scheme + 3);
            if (result->status < 300 || result->status >= 400 || slash == std::string::npos) {
                error = fmt::format("HTTP {}", result->status);
                return false;
            }
            host = location.substr(0, slash);
            path = location.substr(slash);
        }
        error = "too many redirects";
        return false;
    }

    bool Open() {
        if (!Resolve()) {
            return false;
        }
        const u64 tail_start = zip_size > 65558 ? zip_size - 65558 : 0;
        const std::optional<std::string> tail =
            Fetch(fmt::format("bytes={}-{}", tail_start, zip_size - 1));
        if (!tail) {
            return false;
        }
        const size_t end = tail->rfind(std::string{"PK\x05\x06", 4});
        if (end == std::string::npos || end + 22 > tail->size()) {
            error = "no zip directory";
            return false;
        }
        u64 directory_size = U32(*tail, end + 12);
        u64 directory_offset = U32(*tail, end + 16);
        if (directory_offset == 0xFFFFFFFF && end >= 20 &&
            tail->compare(end - 20, 4, std::string{"PK\x06\x07", 4}) == 0) {
            const u64 record = U64(*tail, end - 20 + 8);
            const std::optional<std::string> zip64 =
                Fetch(fmt::format("bytes={}-{}", record, record + 55));
            if (!zip64 || zip64->size() < 56) {
                error = "bad zip directory";
                return false;
            }
            directory_size = U64(*zip64, 40);
            directory_offset = U64(*zip64, 48);
        }
        const std::optional<std::string> directory = Fetch(
            fmt::format("bytes={}-{}", directory_offset, directory_offset + directory_size - 1));
        if (!directory) {
            return false;
        }
        for (size_t at = 0; at + 46 <= directory->size() && U32(*directory, at) == 0x02014b50;) {
            const u16 name_length = U16(*directory, at + 28);
            const u16 extra_length = U16(*directory, at + 30);
            const u16 comment_length = U16(*directory, at + 32);
            ZipEntry entry{
                .method = U16(*directory, at + 10),
                .crc = U32(*directory, at + 16),
                .compressed = U32(*directory, at + 20),
                .size = U32(*directory, at + 24),
                .offset = U32(*directory, at + 42),
            };
            const size_t extra_end = at + 46 + name_length + extra_length;
            if (extra_end + comment_length > directory->size()) {
                error = "bad zip directory";
                return false;
            }
            const std::string name = directory->substr(at + 46, name_length);
            // Zip64 sizes and offset, in this order, for the fields that overflowed.
            for (size_t extra = at + 46 + name_length; extra + 4 <= extra_end;) {
                const u16 id = U16(*directory, extra);
                const u16 length = U16(*directory, extra + 2);
                const size_t record_end = std::min<size_t>(extra + 4 + length, extra_end);
                if (id == 0x0001) {
                    size_t field = extra + 4;
                    for (u64* value : {&entry.size, &entry.compressed, &entry.offset}) {
                        if (*value == 0xFFFFFFFF && field + 8 <= record_end) {
                            *value = U64(*directory, field);
                            field += 8;
                        }
                    }
                }
                extra += 4 + length;
            }
            entries.emplace(name, entry);
            at += 46 + name_length + extra_length + comment_length;
        }
        return true;
    }

    const ZipEntry* Find(const std::string& name) const {
        const auto it = entries.find(name);
        return it == entries.end() ? nullptr : &it->second;
    }

    std::optional<std::string> Read(const ZipEntry& entry,
                                    const std::function<bool(u64)>& progress = {}) {
        const std::optional<std::string> header =
            Fetch(fmt::format("bytes={}-{}", entry.offset, entry.offset + 29));
        if (!header) {
            return std::nullopt;
        }
        if (header->size() < 30 || U32(*header, 0) != 0x04034b50) {
            error = "bad zip entry";
            return std::nullopt;
        }
        const u64 start = entry.offset + 30 + U16(*header, 26) + U16(*header, 28);
        std::string data;
        if (entry.compressed != 0) {
            std::optional<std::string> fetched =
                Fetch(fmt::format("bytes={}-{}", start, start + entry.compressed - 1), progress);
            if (!fetched) {
                return std::nullopt;
            }
            data = std::move(*fetched);
        }
        std::string out;
        if (entry.method == 0) {
            out = std::move(data);
        } else if (entry.method == 8) {
            out.resize(entry.size);
            z_stream stream{};
            if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
                error = "zlib";
                return std::nullopt;
            }
            stream.next_in = reinterpret_cast<Bytef*>(data.data());
            stream.avail_in = static_cast<uInt>(data.size());
            stream.next_out = reinterpret_cast<Bytef*>(out.data());
            stream.avail_out = static_cast<uInt>(out.size());
            const int result = inflate(&stream, Z_FINISH);
            inflateEnd(&stream);
            if (result != Z_STREAM_END || stream.total_out != entry.size) {
                error = "could not unpack";
                return std::nullopt;
            }
        } else {
            error = "unknown zip compression";
            return std::nullopt;
        }
        const uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(out.data()),
                                static_cast<uInt>(out.size()));
        if (crc != entry.crc) {
            error = "damaged download (checksum)";
            return std::nullopt;
        }
        return out;
    }

    bool canceled{};
    std::string error;

private:
    std::unique_ptr<httplib::Client> MakeClient() const {
        auto client = std::make_unique<httplib::Client>(host);
        client->set_connection_timeout(30);
        client->set_read_timeout(30);
        client->set_write_timeout(30);
#ifdef YUZU_BUNDLED_OPENSSL
        client->load_ca_cert_store(kCert, sizeof(kCert));
#endif
        return client;
    }

    std::optional<std::string> Fetch(const std::string& range,
                                     const std::function<bool(u64)>& progress = {}) {
        std::string body;
        int status = 0;
        const auto result = MakeClient()->Get(
            path, httplib::Headers{{"Range", range}},
            [&status](const httplib::Response& response) {
                status = response.status;
                return response.status == 206;
            },
            [&](const char* data, size_t length) {
                body.append(data, length);
                if (progress && !progress(body.size())) {
                    canceled = true;
                    return false;
                }
                return true;
            });
        if (!result || status != 206) {
            error = result ? fmt::format("HTTP {}", status) : httplib::to_string(result.error());
            return std::nullopt;
        }
        return body;
    }

    std::string host;
    std::string path;
    u64 zip_size{};
    std::map<std::string, ZipEntry> entries;
};

QString PathText(const std::filesystem::path& path) {
    return QString::fromStdWString(path.wstring());
}

/// Runs work on another thread behind a progress dialog. work gets the progress to fill in (0 to
/// 1000) and a flag that says the user cancelled.
template <typename Work>
bool RunWithProgress(QWidget* parent, const QString& title, const QString& text, Work&& work) {
    std::atomic<int> progress{};
    std::atomic<bool> canceled{};
    QProgressDialog dialog(text, QObject::tr("Cancel"), 0, 1000, parent);
    dialog.setWindowTitle(title);
    dialog.setWindowModality(Qt::WindowModal);
    dialog.setMinimumDuration(0);
    dialog.setAutoClose(false);
    dialog.setAutoReset(false);
    dialog.setValue(0);
    QEventLoop loop;
    QFutureWatcher<bool> watcher;
    QTimer timer;
    QObject::connect(&watcher, &QFutureWatcher<bool>::finished, &loop, &QEventLoop::quit);
    QObject::connect(&dialog, &QProgressDialog::canceled, &loop, [&canceled] { canceled = true; });
    QObject::connect(&timer, &QTimer::timeout, &dialog, [&] {
        if (!canceled) {
            dialog.setValue(progress);
        }
    });
    timer.start(100);
    watcher.setFuture(QtConcurrent::run([&] { return work(progress, canceled); }));
    loop.exec();
    return watcher.result() && !canceled;
}

bool ConfirmLicences(QWidget* parent, const QString& text, const std::string& licences) {
    QDialog dialog(parent);
    dialog.setWindowTitle(QObject::tr("Download NVIDIA DLSS"));
    dialog.resize(640, 480);
    QVBoxLayout* const layout = new QVBoxLayout(&dialog);
    QLabel* const label = new QLabel(text, &dialog);
    label->setWordWrap(true);
    layout->addWidget(label);
    QPlainTextEdit* const licence_text =
        new QPlainTextEdit(QString::fromStdString(licences), &dialog);
    licence_text->setReadOnly(true);
    layout->addWidget(licence_text);
    QDialogButtonBox* const buttons = new QDialogButtonBox(QDialogButtonBox::Cancel, &dialog);
    buttons->addButton(QObject::tr("Accept and Download"), QDialogButtonBox::AcceptRole);
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);
    return dialog.exec() == QDialog::Accepted;
}

struct File {
    std::string name;
    const ZipEntry* entry;
};

/// Downloads and checks every file before any is put in place, so the folder never mixes releases.
bool FetchFiles(RemoteZip& zip, const std::vector<File>& files, const std::filesystem::path& folder,
                std::atomic<int>& progress, const std::atomic<bool>& canceled) {
    // The download address from the first step only lasts a few minutes.
    if (!zip.Resolve()) {
        return false;
    }
    u64 total = 0;
    for (const File& file : files) {
        total += file.entry->compressed;
    }
    std::error_code ec;
    std::filesystem::create_directories(folder, ec);
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> checked;
    const auto fail = [&](std::string error) {
        zip.error = std::move(error);
        for (const auto& [partial, target] : checked) {
            std::filesystem::remove(partial, ec);
        }
        return false;
    };
    u64 done = 0;
    for (const File& file : files) {
        const std::optional<std::string> contents = zip.Read(*file.entry, [&](u64 received) {
            progress = static_cast<int>((done + received) * 1000 / std::max<u64>(total, 1));
            return !canceled;
        });
        if (!contents) {
            return fail(zip.error);
        }
        done += file.entry->compressed;
        const std::filesystem::path target = folder / file.name;
        std::filesystem::path partial = target;
        partial += L".download";
        checked.emplace_back(partial, target);
        {
            std::ofstream stream(partial, std::ios::binary | std::ios::trunc);
            stream.write(contents->data(), static_cast<std::streamsize>(contents->size()));
            stream.close();
            if (!stream) {
                return fail("could not write " + Common::FS::PathToUTF8String(partial));
            }
        }
        if (!Streamline::IsGenuine(partial, file.name.starts_with("sl."))) {
            return fail(file.name + " is not signed by NVIDIA");
        }
    }
    // The old files move aside first, so a failed save puts every one of them back.
    std::vector<std::pair<std::filesystem::path, std::filesystem::path>> replaced;
    for (const auto& [partial, target] : checked) {
        std::filesystem::path backup;
        std::error_code move_ec;
        if (std::filesystem::exists(target, ec)) {
            backup = target;
            backup += L".old";
            std::filesystem::remove(backup, ec);
            std::filesystem::rename(target, backup, move_ec);
        }
        if (!move_ec) {
            replaced.emplace_back(backup, target);
            std::filesystem::rename(partial, target, move_ec);
        }
        if (move_ec) {
            for (const auto& [old, current] : replaced) {
                std::filesystem::remove(current, ec);
                if (!old.empty()) {
                    std::filesystem::rename(old, current, ec);
                }
            }
            return fail("could not save " + Common::FS::PathToUTF8String(target));
        }
    }
    for (const auto& [backup, target] : replaced) {
        if (!backup.empty()) {
            std::filesystem::remove(backup, ec);
        }
        LOG_INFO(Frontend, "Downloaded {} from NVIDIA's Streamline {} release",
                 Common::FS::PathToUTF8String(target), RELEASE_VERSION);
    }
    return true;
}

} // Anonymous namespace

NvidiaDlssPanel::NvidiaDlssPanel(QWidget* parent) : QWidget(parent) {
    QVBoxLayout* const layout = new QVBoxLayout(this);
    layout->setContentsMargins(0, 0, 0, 0);
    status = new QLabel(this);
    status->setWordWrap(true);
    status->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(status);
    QHBoxLayout* const row = new QHBoxLayout;
    download_button = new QPushButton(tr("Download from NVIDIA (32 MB)..."), this);
    QPushButton* const folder_button = new QPushButton(tr("Open Folder"), this);
    row->addWidget(download_button);
    row->addWidget(folder_button);
    row->addStretch();
    layout->addLayout(row);
    connect(download_button, &QPushButton::clicked, this, &NvidiaDlssPanel::Download);
    connect(folder_button, &QPushButton::clicked, this, [] {
        const std::filesystem::path folder = Streamline::FindDlssFiles().folder;
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        QDesktopServices::openUrl(QUrl::fromLocalFile(PathText(folder)));
    });
}

void NvidiaDlssPanel::showEvent(QShowEvent* event) {
    Refresh();
    QWidget::showEvent(event);
}

void NvidiaDlssPanel::Refresh() {
    const Streamline::DlssFiles files = Streamline::FindDlssFiles();
    QString text;
    if (files.Ready()) {
        const bool app = files.model.empty();
        text = (app ? tr("Ready: Streamline %1, DLSS %2 from the NVIDIA app.")
                    : tr("Ready: Streamline %1, DLSS %2."))
                   .arg(QString::fromStdString(files.interposer_version),
                        QString::fromStdString(app ? files.app_model_version
                                                   : files.model_version));
    } else if (files.missing.empty()) {
        text = tr("The Streamline files (sl.*) are from different releases. FSR 3.1 is used until "
                  "they match.");
    } else {
        QStringList names;
        for (const std::string& name : files.missing) {
            names << QString::fromStdString(name);
        }
        text = tr("Missing: %1. FSR 3.1 is used until they are there.")
                   .arg(names.join(QStringLiteral(", ")));
    }
    status->setText(text);
    status->setToolTip(tr("Folder: %1").arg(PathText(files.folder)));
    download_button->setEnabled(!files.Ready());
}

void NvidiaDlssPanel::Download() {
    const QString title = tr("NVIDIA DLSS");
    const std::filesystem::path folder = Streamline::FindDlssFiles().folder;
    RemoteZip zip;
    const auto report = [&] {
        if (zip.error.empty()) {
            return;
        }
        LOG_ERROR(Frontend, "NVIDIA DLSS download failed: {}", zip.error);
        QMessageBox::warning(this, title,
                             tr("Could not download NVIDIA's files: %1")
                                 .arg(QString::fromStdString(zip.error)));
    };

    std::string licences;
    std::vector<File> files;
    const bool opened = RunWithProgress(
        this, title, tr("Contacting NVIDIA's download..."),
        [&](std::atomic<int>&, const std::atomic<bool>& canceled) {
            if (!zip.Open()) {
                return false;
            }
            for (const char* const name : {STREAMLINE_LICENSE_ENTRY, DLSS_LICENSE_ENTRY}) {
                const ZipEntry* const entry = zip.Find(name);
                const std::optional<std::string> text = entry ? zip.Read(*entry) : std::nullopt;
                if (!text || text->empty()) {
                    zip.error = "could not retrieve NVIDIA's licence text";
                    return false;
                }
                licences += fmt::format("==== {} ====\n\n{}\n\n", name, *text);
            }
            for (const char* const name : Streamline::RequiredFiles()) {
                const ZipEntry* const entry = zip.Find(BIN_DIR + std::string{name});
                if (!entry) {
                    zip.error = std::string{name} + " is not in the release";
                    return false;
                }
                files.push_back({name, entry});
            }
            return !canceled;
        });
    if (!opened) {
        report();
        return;
    }
    QStringList names;
    for (const File& file : files) {
        names << QString::fromStdString(file.name);
    }
    if (!ConfirmLicences(this,
                         tr("This downloads %1 from NVIDIA's Streamline %2 release on GitHub into "
                            "%3.\n\nThese files are NVIDIA's, under NVIDIA's licence terms below.")
                             .arg(names.join(QStringLiteral(", ")),
                                  QString::fromLatin1(RELEASE_VERSION), PathText(folder)),
                         licences)) {
        return;
    }
    const bool saved =
        RunWithProgress(this, title, tr("Downloading NVIDIA's DLSS files..."),
                        [&](std::atomic<int>& progress, const std::atomic<bool>& canceled) {
                            return FetchFiles(zip, files, folder, progress, canceled);
                        });
    Refresh();
    if (!saved && !zip.canceled) {
        report();
    } else if (saved) {
        QMessageBox::information(
            this, title, tr("NVIDIA DLSS is ready. It is used the next time a game starts."));
    }
}
