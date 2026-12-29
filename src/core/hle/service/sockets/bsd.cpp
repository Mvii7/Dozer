// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <optional>
#include <span>
#include <memory>
#include <utility>
#include <vector>

#include <fmt/ranges.h>

#include "common/logging.h"
#include "common/socket_types.h"
#include "common/zstd_compression.h"
#include "core/core.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/ipc_helpers.h"
#include "core/hle/service/sockets/bsd.h"
#include "core/hle/service/sockets/sockets_translate.h"
#include "core/internal_network/network.h"
#include "core/internal_network/socket_proxy.h"
#include "core/internal_network/sockets.h"
#include "network/network.h"
#include <common/settings.h>

namespace Service::Sockets {

namespace {

bool IsConnectionBased(Type type) {
    switch (type) {
    case Type::STREAM:
        return true;
    case Type::DGRAM:
        return false;
    default:
        UNIMPLEMENTED_MSG("Unimplemented type={}", type);
        return false;
    }
}

bool LoopbackOnly(bool is_connection_based) {
    return is_connection_based && Settings::values.airplane_mode.GetValue();
}

bool IsLoopback(const Network::SockAddrIn& addr) {
    return addr.ip[0] == 127;
}

template <typename T>
T GetValue(std::span<const u8> buffer) {
    T t{};
    std::memcpy(&t, buffer.data(), (std::min)(sizeof(T), buffer.size()));
    return t;
}

template <typename T>
void PutValue(std::span<u8> buffer, const T& t) {
    std::memcpy(buffer.data(), &t, (std::min)(sizeof(T), buffer.size()));
}

/// Opens a non-blocking host loopback UDP socket connected to its own address, so that it receives
/// what it sends and a host poll sees it as readable once something is queued.
Network::Errno OpenSignalSocket(Network::Socket& socket) {
    Network::Errno host_errno =
        socket.Initialize(Network::Domain::INET, Network::Type::DGRAM, Network::Protocol::UDP);
    if (host_errno != Network::Errno::SUCCESS) {
        return host_errno;
    }
    host_errno = socket.Bind(Network::SockAddrIn{
        .family = Network::Domain::INET,
        .ip = {127, 0, 0, 1},
        .portno = 0,
    });
    if (host_errno != Network::Errno::SUCCESS) {
        return host_errno;
    }
    const auto [address, name_errno] = socket.GetSockName();
    if (name_errno != Network::Errno::SUCCESS) {
        return name_errno;
    }
    host_errno = socket.Connect(address);
    if (host_errno != Network::Errno::SUCCESS) {
        return host_errno;
    }
    return socket.SetNonBlock(true);
}

/// nn::socket::EventFdFlags
constexpr u32 EVENT_FD_FLAG_SEMAPHORE = 1;
constexpr u32 EVENT_FD_FLAG_NONBLOCK = 4;

/// recvmmsg flag: receive without waiting after the first message.
constexpr u32 FLAG_MSG_WAITFORONE = 0x80000;
/// sendmmsg flag: raise no SIGPIPE, which the host send never does here.
constexpr u32 FLAG_MSG_NOSIGNAL = 0x20000;

/// The serialized messages of RecvMMsg or SendMMsg, from their in/out buffer; empty if unreadable.
std::vector<u8> ReadMessages(HLERequestContext& ctx) {
    std::vector<u8> messages;
    if (!ctx.BufferDescriptorB().empty()) {
        const auto& buffer = ctx.BufferDescriptorB()[0];
        messages.resize(buffer.Size());
        if (!ctx.GetMemory().ReadBlock(buffer.Address(), messages.data(), messages.size())) {
            messages.clear();
        }
    }
    return messages;
}

/// The fields of a message serialized for RecvMMsg or SendMMsg, in its buffer.
struct SerializedMessage {
    std::span<u8> name;
    std::span<u8> control;
    std::span<u8> msg_flags;
    std::span<u8> msg_len;
};

/// Takes the fields of the messages serialized for RecvMMsg or SendMMsg, in order.
class MessageParser {
public:
    explicit MessageParser(std::span<u8> buffer_) : buffer{buffer_} {}

    /// The next size bytes; nullopt, taking nothing, if fewer are left.
    std::optional<std::span<u8>> Take(u64 size) {
        if (buffer.size() - offset < size) {
            return std::nullopt;
        }
        const std::span<u8> field = buffer.subspan(offset, static_cast<size_t>(size));
        offset += static_cast<size_t>(size);
        return field;
    }

    /// The next field after its size, a u64 for size_width 8 and a u32 otherwise.
    std::optional<std::span<u8>> TakeSized(size_t size_width) {
        const auto size_field = Take(size_width);
        if (!size_field) {
            return std::nullopt;
        }
        return Take(size_width == sizeof(u64) ? GetValue<u64>(*size_field)
                                              : GetValue<u32>(*size_field));
    }

    /// The next message, with its iovs put in iovs; nullopt if the buffer ends first. Its layout:
    /// a u32 name size and the name, a u32 iov count and each iov as a u64 size and its data, a
    /// u32 control size and the control data, then u32 msg_flags and u32 msg_len.
    std::optional<SerializedMessage> TakeMessage(std::vector<std::span<u8>>& iovs) {
        iovs.clear();
        const auto name = TakeSized(sizeof(u32));
        const auto iov_count = name ? Take(sizeof(u32)) : std::nullopt;
        if (!iov_count) {
            return std::nullopt;
        }
        // Each iov takes at least its size field, so a count past what the buffer holds fails
        // the parse instead of growing iovs past the buffer's size.
        const u32 count = GetValue<u32>(*iov_count);
        for (u32 index = 0; index < count; ++index) {
            const auto iov = TakeSized(sizeof(u64));
            if (!iov) {
                return std::nullopt;
            }
            iovs.push_back(*iov);
        }
        const auto control = TakeSized(sizeof(u32));
        const auto msg_flags = control ? Take(sizeof(u32)) : std::nullopt;
        const auto msg_len = msg_flags ? Take(sizeof(u32)) : std::nullopt;
        if (!msg_len) {
            return std::nullopt;
        }
        return SerializedMessage{
            .name = *name,
            .control = *control,
            .msg_flags = *msg_flags,
            .msg_len = *msg_len,
        };
    }

private:
    std::span<u8> buffer;
    size_t offset = 0;
};

} // Anonymous namespace

void BSD_USA::PollWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->PollImpl(write_buffer, read_buffer, nfds, timeout);
}

void BSD_USA::PollWork::Response(HLERequestContext& ctx) {
    if (write_buffer.size() > 0) {
        ctx.WriteBuffer(write_buffer);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::AcceptWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->AcceptImpl(fd, write_buffer);
}

void BSD_USA::AcceptWork::Response(HLERequestContext& ctx) {
    if (write_buffer.size() > 0) {
        ctx.WriteBuffer(write_buffer);
    }

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::ConnectWork::Execute(BSD_USA* bsd) {
    bsd_errno = bsd->ConnectImpl(fd, addr);
}

void BSD_USA::ConnectWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::RecvWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->RecvImpl(fd, flags, message);
}

void BSD_USA::RecvWork::Response(HLERequestContext& ctx) {
    ctx.WriteBuffer(message);

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::RecvFromWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->RecvFromImpl(fd, flags, message, addr);
}

void BSD_USA::RecvFromWork::Response(HLERequestContext& ctx) {
    ctx.WriteBuffer(message, 0);
    if (!addr.empty()) {
        ctx.WriteBuffer(addr, 1);
    }

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(addr.size()));
}

void BSD_USA::SendWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->SendImpl(fd, flags, message);
}

void BSD_USA::SendWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SendToWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->SendToImpl(fd, flags, message, addr);
}

void BSD_USA::SendToWork::Response(HLERequestContext& ctx) {
    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::ReadWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->ReadImpl(fd, message);
}

void BSD_USA::ReadWork::Response(HLERequestContext& ctx) {
    if (ret > 0) {
        ctx.WriteBuffer(message);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::RecvMMsgWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->RecvMMsgImpl(fd, vlen, flags, messages);
}

void BSD_USA::RecvMMsgWork::Response(HLERequestContext& ctx) {
    // The reply carries the received messages.
    if (ret > 0) {
        ctx.WriteBuffer(messages);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SendMMsgWork::Execute(BSD_USA* bsd) {
    std::tie(ret, bsd_errno) = bsd->SendMMsgImpl(fd, vlen, flags, messages);
}

void BSD_USA::SendMMsgWork::Response(HLERequestContext& ctx) {
    // msg_len of each sent message was filled in.
    if (ret > 0) {
        ctx.WriteBuffer(messages);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::RegisterClient(HLERequestContext& ctx) {
    LOG_WARNING(Service, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 3};

    rb.Push(ResultSuccess);
    rb.Push<s32>(0); // bsd errno
}

void BSD_USA::StartMonitoring(HLERequestContext& ctx) {
    LOG_WARNING(Service, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 2};

    rb.Push(ResultSuccess);
}

void BSD_USA::Unknown36(HLERequestContext& ctx) {
    // Sent once per session by nn::socket::Initialize (SDK 18+) right before StartMonitoring:
    // in u32 (first word of the socket config) and the client pid, out u32 where non-zero fails
    // the initialization.
    IPC::ResponseBuilder rb{ctx, 3};
    rb.Push(ResultSuccess);
    rb.Push<u32>(0);
}

void BSD_USA::Socket(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const u32 domain = rp.Pop<u32>();
    const u32 type = rp.Pop<u32>();
    const u32 protocol = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. domain={} type={} protocol={}", domain, type, protocol);

    const auto [fd, bsd_errno] = SocketImpl(Domain(domain), Type(type), Protocol(protocol));

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(fd);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SocketExempt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const u32 domain = rp.Pop<u32>();
    const u32 type = rp.Pop<u32>();
    const u32 protocol = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. domain={} type={} protocol={}", domain, type, protocol);

    auto [fd, bsd_errno] = SocketImpl(Domain(domain), Type(type), Protocol(protocol));
    if (bsd_errno == Errno::SUCCESS) {
        bsd_errno = ShutdownImpl(fd, 0);
    }

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(fd);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::Select(HLERequestContext& ctx) {
    LOG_DEBUG(Service, "(STUBBED) called");

    IPC::ResponseBuilder rb{ctx, 4};

    rb.Push(ResultSuccess);
    rb.Push<u32>(0); // ret
    rb.Push<u32>(0); // bsd errno
}

void BSD_USA::Poll(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 nfds = rp.Pop<s32>();
    const s32 timeout = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. nfds={} timeout={}", nfds, timeout);

    ExecuteWork(ctx, PollWork{
                         .nfds = nfds,
                         .timeout = timeout,
                         .read_buffer = ctx.ReadBuffer(),
                         .write_buffer = std::vector<u8>(ctx.GetWriteBufferSize()),
                     });
}

void BSD_USA::Accept(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    ExecuteWork(ctx, AcceptWork{
                         .fd = fd,
                         .write_buffer = std::vector<u8>(ctx.GetWriteBufferSize()),
                     });
}

void BSD_USA::Bind(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} addrlen={}", fd, ctx.GetReadBufferSize());
    BuildErrnoResponse(ctx, BindImpl(fd, ctx.ReadBuffer()));
}

void BSD_USA::Connect(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} addrlen={}", fd, ctx.GetReadBufferSize());

    ExecuteWork(ctx, ConnectWork{
                         .fd = fd,
                         .addr = ctx.ReadBuffer(),
                     });
}

void BSD_USA::GetPeerName(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    std::vector<u8> write_buffer(ctx.GetWriteBufferSize());
    const Errno bsd_errno = GetPeerNameImpl(fd, write_buffer);

    ctx.WriteBuffer(write_buffer);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno != Errno::SUCCESS ? -1 : 0);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::GetSockName(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    std::vector<u8> write_buffer(ctx.GetWriteBufferSize());
    const Errno bsd_errno = GetSockNameImpl(fd, write_buffer);

    ctx.WriteBuffer(write_buffer);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno != Errno::SUCCESS ? -1 : 0);
    rb.PushEnum(bsd_errno);
    rb.Push<u32>(static_cast<u32>(write_buffer.size()));
}

void BSD_USA::GetSockOpt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 level = rp.Pop<u32>();
    const auto optname = static_cast<OptName>(rp.Pop<u32>());

    std::vector<u8> optval(ctx.GetWriteBufferSize());

    LOG_DEBUG(Service, "called. fd={} level={} optname={:#x} len={:#x}", fd, level, optname,
              optval.size());

    const Errno err = GetSockOptImpl(fd, level, optname, optval);

    ctx.WriteBuffer(optval);

    IPC::ResponseBuilder rb{ctx, 5};
    rb.Push(ResultSuccess);
    rb.Push<s32>(err == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(err);
    rb.Push<u32>(static_cast<u32>(optval.size()));
}

void BSD_USA::Listen(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const s32 backlog = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} backlog={}", fd, backlog);

    BuildErrnoResponse(ctx, ListenImpl(fd, backlog));
}

void BSD_USA::Fcntl(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const s32 cmd = rp.Pop<s32>();
    const s32 arg = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} cmd={} arg={}", fd, cmd, arg);

    const auto [ret, bsd_errno] = FcntlImpl(fd, static_cast<FcntlCmd>(cmd), arg);

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(ret);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::SetSockOpt(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 level = rp.Pop<u32>();
    const OptName optname = static_cast<OptName>(rp.Pop<u32>());
    const auto optval = ctx.ReadBuffer();

    LOG_DEBUG(Service, "called. fd={} level={} optname={:#x} optlen={}", fd, level,
              static_cast<u32>(optname), optval.size());

    BuildErrnoResponse(ctx, SetSockOptImpl(fd, level, optname, optval));
}

void BSD_USA::Shutdown(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const s32 how = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} how={}", fd, how);

    BuildErrnoResponse(ctx, ShutdownImpl(fd, how));
}

void BSD_USA::Recv(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={}", fd, flags, ctx.GetWriteBufferSize());

    ExecuteWork(ctx, RecvWork{
                         .fd = fd,
                         .flags = flags,
                         .message = std::vector<u8>(ctx.GetWriteBufferSize()),
                     });
}

void BSD_USA::RecvFrom(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={} addrlen={}", fd, flags,
              ctx.GetWriteBufferSize(0), ctx.GetWriteBufferSize(1));

    ExecuteWork(ctx, RecvFromWork{
                         .fd = fd,
                         .flags = flags,
                         .message = std::vector<u8>(ctx.GetWriteBufferSize(0)),
                         .addr = std::vector<u8>(ctx.GetWriteBufferSize(1)),
                     });
}

void BSD_USA::Send(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};

    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags={:#x} len={}", fd, flags, ctx.GetReadBufferSize());

    ExecuteWork(ctx, SendWork{
                         .fd = fd,
                         .flags = flags,
                         .message = ctx.ReadBuffer(),
                     });
}

void BSD_USA::SendTo(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 flags = rp.Pop<u32>();

    LOG_DEBUG(Service, "called. fd={} flags=0x{} len={} addrlen={}", fd, flags,
              ctx.GetReadBufferSize(0), ctx.GetReadBufferSize(1));

    ExecuteWork(ctx, SendToWork{
                         .fd = fd,
                         .flags = flags,
                         .message = ctx.ReadBuffer(0),
                         .addr = ctx.ReadBuffer(1),
                     });
}

void BSD_USA::RecvMMsg(HLERequestContext& ctx) {
    // The timeout is a timespec at its 8-byte alignment.
    struct InputParameters {
        s32 fd;
        u32 vlen;
        u32 flags;
        u32 reserved;
        s64 timeout_seconds;
        s64 timeout_nanoseconds;
    };
    static_assert(sizeof(InputParameters) == 0x20);

    IPC::RequestParser rp{ctx};
    const auto input = rp.PopRaw<InputParameters>();

    // The messages arrive serialized in the in/out buffer, which takes the received ones back.
    std::vector<u8> messages = ReadMessages(ctx);

    LOG_DEBUG(Service, "called. fd={} vlen={} flags={:#x} timeout={}s+{}ns len={}", input.fd,
              input.vlen, input.flags, input.timeout_seconds, input.timeout_nanoseconds,
              messages.size());

    ExecuteWork(ctx, RecvMMsgWork{
                         .fd = input.fd,
                         .vlen = input.vlen,
                         .flags = input.flags,
                         .messages = std::move(messages),
                     });
}

void BSD_USA::SendMMsg(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();
    const u32 vlen = rp.Pop<u32>();
    const u32 flags = rp.Pop<u32>();

    // The messages arrive serialized in the in/out buffer, which takes their msg_len back.
    std::vector<u8> messages = ReadMessages(ctx);

    LOG_DEBUG(Service, "called. fd={} vlen={} flags={:#x} len={}", fd, vlen, flags,
              messages.size());

    ExecuteWork(ctx, SendMMsgWork{
                         .fd = fd,
                         .vlen = vlen,
                         .flags = flags,
                         .messages = std::move(messages),
                     });
}

void BSD_USA::Write(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} len={}", fd, ctx.GetReadBufferSize());

    ExecuteWork(ctx, SendWork{
                         .fd = fd,
                         .flags = 0,
                         .message = ctx.ReadBuffer(),
                     });
}

void BSD_USA::Read(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={} len={}", fd, ctx.GetWriteBufferSize());

    ExecuteWork(ctx, ReadWork{
                         .fd = fd,
                         .message = std::vector<u8>(ctx.GetWriteBufferSize()),
                     });
}

void BSD_USA::Close(HLERequestContext& ctx) {
    IPC::RequestParser rp{ctx};
    const s32 fd = rp.Pop<s32>();

    LOG_DEBUG(Service, "called. fd={}", fd);

    BuildErrnoResponse(ctx, CloseImpl(fd));
}

/// @brief Only bsd:s is able to dup()
void BSD_USA::DuplicateSocket(HLERequestContext& ctx) {
    struct InputParameters {
        s32 fd;
        u64 reserved;
    };
    static_assert(sizeof(InputParameters) == 0x10);

    struct OutputParameters {
        s32 ret;
        Errno bsd_errno;
    };
    static_assert(sizeof(OutputParameters) == 0x8);

    IPC::RequestParser rp{ctx};
    auto input = rp.PopRaw<InputParameters>();

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    if (is_user) {
        rb.PushRaw(OutputParameters{
            .ret = 0,
            .bsd_errno = Errno::INVAL,
        });
        return;
    }

    auto const res_v = DuplicateSocketImpl(input.fd);
    if (auto* res = std::get_if<s32>(&res_v)) {
        rb.PushRaw(OutputParameters{
            .ret = *res,
            .bsd_errno = Errno::SUCCESS,
        });
    } else {
        auto* err = std::get_if<Errno>(&res_v);
        rb.PushRaw(OutputParameters{
            .ret = 0,
            .bsd_errno = *err,
        });
    }
}

void BSD_USA::EventFd(HLERequestContext& ctx) {
    // The flags come first in the request; initval follows at its 8-byte alignment.
    struct InputParameters {
        u32 flags;
        u64 initval;
    };
    static_assert(sizeof(InputParameters) == 0x10);

    IPC::RequestParser rp{ctx};
    const auto input = rp.PopRaw<InputParameters>();

    LOG_DEBUG(Service, "called. initval={} flags={:#x}", input.initval, input.flags);

    const auto [fd, bsd_errno] = EventFdImpl(input.initval, input.flags);

    IPC::ResponseBuilder rb{ctx, 4};
    rb.Push(ResultSuccess);
    rb.Push<s32>(fd);
    rb.PushEnum(bsd_errno);
}

template <typename Work>
void BSD_USA::ExecuteWork(HLERequestContext& ctx, Work work) {
    work.Execute(this);
    work.Response(ctx);
}

std::pair<s32, Errno> BSD_USA::SocketImpl(Domain domain, Type type, Protocol protocol) {
    // The host network layer only speaks IPv4; refuse other families like a stack without them
    // instead of asserting in the translation tables.
    if (domain != Domain::Unspecified && domain != Domain::INET) {
        return {-1, Errno::AFNOSUPPORT};
    }

    // user bsd:u has restrictions on SOCK_SEQPACKET and SOCK_RAW
    if (is_user && (type == Type::SEQPACKET || type == Type::RAW)) {
        if (type == Type::RAW && domain == Domain::INET && protocol == Protocol::ICMP) {
            // fine, can use on bsd:s and bsd:u
        } else {
            return {-1, Errno::INVAL};
        }
    }

    [[maybe_unused]] const bool unk_flag = (static_cast<u32>(type) & 0x20000000) != 0;
    UNIMPLEMENTED_IF_MSG(unk_flag, "Unknown flag in type");
    type = static_cast<Type>(static_cast<u32>(type) & ~0x20000000);

    // A loopback-only socket is a host one even in a room: room TCP is only stubbed.
    std::shared_ptr<Network::SocketBase> socket;
    auto room_member = Network::GetRoomMember().lock();
    if (!LoopbackOnly(IsConnectionBased(type)) && room_member && room_member->IsConnected()) {
        socket = std::make_shared<Network::ProxySocket>();
    } else {
        socket = std::make_shared<Network::Socket>();
    }
    socket->Initialize(Translate(domain), Translate(type), Translate(protocol));

    // Publish the socket only once it is set up, since the room thread delivers packets to it
    std::scoped_lock lock{file_descriptors_mutex};
    const s32 fd = FindFreeFileDescriptorHandle();
    if (fd < 0) {
        LOG_ERROR(Service, "No more file descriptors available");
        return {-1, Errno::MFILE};
    }

    file_descriptors[fd] = FileDescriptor{
        .socket = std::move(socket),
        .is_connection_based = IsConnectionBased(type),
    };

    LOG_INFO(Service, "New socket fd={}", fd);

    return {fd, Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::PollImpl(std::vector<u8>& write_buffer, std::span<const u8> read_buffer,
                                    s32 nfds, s32 timeout) {
    if (nfds <= 0) {
        // When no entries are provided, -1 is returned with errno zero
        return {-1, Errno::SUCCESS};
    }
    if (read_buffer.size() < nfds * sizeof(PollFD)) {
        return {-1, Errno::INVAL};
    }
    if (write_buffer.size() < nfds * sizeof(PollFD)) {
        return {-1, Errno::INVAL};
    }

    std::vector<PollFD> fds(nfds);
    std::memcpy(fds.data(), read_buffer.data(), nfds * sizeof(PollFD));

    if (timeout >= 0) {
        const s64 seconds = timeout / 1000;
        const u64 nanoseconds = 1'000'000 * (static_cast<u64>(timeout) % 1000);

        if (seconds < 0) {
            return {-1, Errno::INVAL};
        }
        if (nanoseconds > 999'999'999) {
            return {-1, Errno::INVAL};
        }
    } else if (timeout != -1) {
        return {-1, Errno::INVAL};
    }

    // The copies keep the sockets alive while Network::Poll waits, even if another bsd thread
    // closes one of them meanwhile
    std::vector<std::shared_ptr<Network::SocketBase>> sockets(fds.size());
    {
        std::scoped_lock lock{file_descriptors_mutex};
        for (size_t i = 0; i < fds.size(); ++i) {
            PollFD& pollfd = fds[i];
            ASSERT(False(pollfd.revents));

            if (pollfd.fd >= static_cast<s32>(MAX_FD) || pollfd.fd < 0) {
                LOG_ERROR(Service, "File descriptor handle={} is invalid", pollfd.fd);
                pollfd.revents = PollEvents{};
                return {0, Errno::SUCCESS};
            }

            const std::optional<FileDescriptor>& descriptor = file_descriptors[pollfd.fd];
            if (!descriptor) {
                LOG_TRACE(Service, "File descriptor handle={} is not allocated", pollfd.fd);
                pollfd.revents = PollEvents::Nval;
                return {0, Errno::SUCCESS};
            }
            sockets[i] = descriptor->socket;
        }
    }

    std::vector<Network::PollFD> host_pollfds(fds.size());
    for (size_t i = 0; i < fds.size(); ++i) {
        host_pollfds[i] = Network::PollFD{
            .socket = sockets[i].get(),
            .events = Translate(fds[i].events),
            .revents = Network::PollEvents{},
        };
    }

    const auto result = Network::Poll(host_pollfds, timeout);

    const size_t num = host_pollfds.size();
    for (size_t i = 0; i < num; ++i) {
        fds[i].revents = Translate(host_pollfds[i].revents);
    }
    std::memcpy(write_buffer.data(), fds.data(), nfds * sizeof(PollFD));

    return Translate(result);
}

std::pair<s32, Errno> BSD_USA::AcceptImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    auto [result, bsd_errno] = descriptor->socket->Accept();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return {-1, Translate(bsd_errno)};
    }

    // Accept may block, so the fd is picked afterwards, in the same critical section as the write
    s32 new_fd;
    {
        std::scoped_lock lock{file_descriptors_mutex};
        new_fd = FindFreeFileDescriptorHandle();
        if (new_fd < 0) {
            LOG_ERROR(Service, "No more file descriptors available");
            return {-1, Errno::MFILE};
        }
        file_descriptors[new_fd] = FileDescriptor{
            .socket = std::move(result.socket),
            .is_connection_based = descriptor->is_connection_based,
        };
    }

    const SockAddrIn guest_addr_in = Translate(result.sockaddr_in);
    PutValue(write_buffer, guest_addr_in);

    return {new_fd, Errno::SUCCESS};
}

Errno BSD_USA::BindImpl(s32 fd, std::span<const u8> addr) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    ASSERT(addr.size() >= 16);

    auto addr_in = GetValue<SockAddrIn>(addr);
    auto host_addr = Translate(addr_in);
    if (LoopbackOnly(descriptor->is_connection_based) && !IsLoopback(host_addr)) {
        if (host_addr.ip != Network::IPv4Address{}) {
            return Errno::ADDRNOTAVAIL;
        }
        host_addr.ip = {127, 0, 0, 1};
    }

    return Translate(descriptor->socket->Bind(host_addr));
}

Errno BSD_USA::ConnectImpl(s32 fd, std::span<const u8> addr) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    ASSERT(addr.size() >= 16);

    auto addr_in = GetValue<SockAddrIn>(addr);
    const auto target = Translate(addr_in);
    if (LoopbackOnly(descriptor->is_connection_based) && !IsLoopback(target)) {
        return Errno::NETUNREACH;
    }

    const Errno result = Translate(descriptor->socket->Connect(target));

    if (result == Errno::ISCONN) {
        LOG_DEBUG(Service, "returned ISCONN - socket already connected");
        return Errno::SUCCESS;
    }

    return result;
}

Errno BSD_USA::GetPeerNameImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    const auto [addr_in, bsd_errno] = descriptor->socket->GetPeerName();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return Translate(bsd_errno);
    }
    const SockAddrIn guest_addrin = Translate(addr_in);

    // Games may pass a plain 16-byte sockaddr_in buffer; fill what fits, as BSD does.
    write_buffer.resize((std::min)(write_buffer.size(), std::size_t{guest_addrin.len}));
    PutValue(write_buffer, guest_addrin);
    return Translate(bsd_errno);
}

Errno BSD_USA::GetSockNameImpl(s32 fd, std::vector<u8>& write_buffer) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    const auto [addr_in, bsd_errno] = descriptor->socket->GetSockName();
    if (bsd_errno != Network::Errno::SUCCESS) {
        return Translate(bsd_errno);
    }
    const SockAddrIn guest_addrin = Translate(addr_in);

    // Games may pass a plain 16-byte sockaddr_in buffer; fill what fits, as BSD does.
    write_buffer.resize((std::min)(write_buffer.size(), std::size_t{guest_addrin.len}));
    PutValue(write_buffer, guest_addrin);
    return Translate(bsd_errno);
}

Errno BSD_USA::ListenImpl(s32 fd, s32 backlog) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    if (LoopbackOnly(descriptor->is_connection_based)) {
        const auto [name, name_errno] = descriptor->socket->GetSockName();
        if (name_errno != Network::Errno::SUCCESS || name.portno == 0) {
            const Network::SockAddrIn loopback{
                .family = Network::Domain::INET,
                .ip = {127, 0, 0, 1},
            };
            if (const auto bind_errno = descriptor->socket->Bind(loopback);
                bind_errno != Network::Errno::SUCCESS) {
                return Translate(bind_errno);
            }
        } else if (!IsLoopback(name)) {
            return Errno::ADDRNOTAVAIL;
        }
    }
    return Translate(descriptor->socket->Listen(backlog));
}

std::pair<s32, Errno> BSD_USA::FcntlImpl(s32 fd, FcntlCmd cmd, s32 arg) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    switch (cmd) {
    case FcntlCmd::GETFL:
        ASSERT(arg == 0);
        return {descriptor->flags, Errno::SUCCESS};
    case FcntlCmd::SETFL: {
        const bool enable = (arg & Network::FLAG_O_NONBLOCK) != 0;
        // Set the mode and the flags together, so SetDontWait never sees one without the other
        std::scoped_lock lock{file_descriptors_mutex};
        const Errno bsd_errno = Translate(descriptor->socket->SetNonBlock(enable));
        if (bsd_errno != Errno::SUCCESS) {
            return {-1, bsd_errno};
        }
        if (auto& entry = file_descriptors[fd]; entry && entry->socket == descriptor->socket) {
            entry->flags = arg;
        }
        return {0, Errno::SUCCESS};
    }
    default:
        UNIMPLEMENTED_MSG("Unimplemented cmd={}", cmd);
        return {-1, Errno::SUCCESS};
    }
}

Errno BSD_USA::GetSockOptImpl(s32 fd, u32 level, OptName optname, std::vector<u8>& optval) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    Network::SocketBase* const socket = descriptor->socket.get();

    // gRPC sets TCP_NODELAY on each connection and closes the socket unless it reads back as set.
    if (level == static_cast<u32>(SocketLevel::TCP) &&
        static_cast<u32>(optname) == TcpOptNoDelay) {
        const auto [enabled, getsockopt_err] = socket->GetNoDelay();
        optval.resize((std::min)(optval.size(), sizeof(u32)));
        PutValue(optval, u32{enabled ? 1U : 0U});
        return Translate(getsockopt_err);
    }

    // An option the host does not report reads back what the guest set (gRPC also reads back
    // SO_REUSEADDR, and Splatoon 3 an 8-byte 0x80000001), or is left empty if never set.
    const auto read_stored = [&] {
        if (!socket->LoadOption(level, static_cast<u32>(optname), optval)) {
            LOG_WARNING(Service, "(STUBBED) getsockopt level={:#x} optname={:#x} was never set",
                        level, static_cast<u32>(optname));
        }
        return Errno::SUCCESS;
    };

    if (level != static_cast<u32>(SocketLevel::SOCKET)) {
        return read_stored();
    }

    switch (optname) {
    case OptName::ERROR_: {
        auto [pending_err, getsockopt_err] = socket->GetPendingError();
        if (getsockopt_err == Network::Errno::SUCCESS) {
            Errno translated_pending_err = Translate(pending_err);
            ASSERT_OR_EXECUTE_MSG(
                optval.size() == sizeof(Errno), { return Errno::INVAL; },
                "Incorrect getsockopt option size");
            optval.resize(sizeof(Errno));
            PutValue(optval, translated_pending_err);
        }
        return Translate(getsockopt_err);
    }
    default:
        return read_stored();
    }
}

Errno BSD_USA::SetSockOptImpl(s32 fd, u32 level, OptName optname, std::span<const u8> optval) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }

    Network::SocketBase* const socket = descriptor->socket.get();
    if (level == static_cast<u32>(SocketLevel::TCP) &&
        static_cast<u32>(optname) == TcpOptNoDelay) {
        if (optval.size() < sizeof(u32)) {
            return Errno::INVAL;
        }
        socket->StoreOption(level, static_cast<u32>(optname), optval);
        return Translate(socket->SetNoDelay(GetValue<u32>(optval) != 0));
    }

    socket->StoreOption(level, static_cast<u32>(optname), optval);

    if (level != static_cast<u32>(SocketLevel::SOCKET)) {
        LOG_WARNING(Service, "(STUBBED) setsockopt with level={}, optname={}", level, optname);
        return Errno::SUCCESS;
    }

    if (optname == OptName::LINGER) {
        ASSERT(optval.size() == sizeof(Linger));
        auto linger = GetValue<Linger>(optval);
        ASSERT(linger.onoff == 0 || linger.onoff == 1);

        return Translate(socket->SetLinger(linger.onoff != 0, linger.linger));
    }

    switch (optname) {
    case OptName::REUSEADDR:
    case OptName::KEEPALIVE:
    case OptName::BROADCAST:
    case OptName::SNDBUF:
    case OptName::RCVBUF:
    case OptName::SNDTIMEO:
    case OptName::RCVTIMEO:
    case OptName::NOSIGPIPE:
        break;
    default:
        // Not taken by the host: kept above so the guest can read it back.
        return Errno::SUCCESS;
    }

    ASSERT(optval.size() == sizeof(u32));
    auto value = GetValue<u32>(optval);

    switch (optname) {
    case OptName::REUSEADDR:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetReuseAddr(value != 0));
    case OptName::KEEPALIVE:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetKeepAlive(value != 0));
    case OptName::BROADCAST:
        ASSERT(value == 0 || value == 1);
        return Translate(socket->SetBroadcast(value != 0));
    case OptName::SNDBUF:
        return Translate(socket->SetSndBuf(value));
    case OptName::RCVBUF:
        return Translate(socket->SetRcvBuf(value));
    case OptName::SNDTIMEO:
        return Translate(socket->SetSndTimeo(value));
    case OptName::RCVTIMEO:
        return Translate(socket->SetRcvTimeo(value));
    case OptName::NOSIGPIPE:
        LOG_WARNING(Service, "(STUBBED) setting NOSIGPIPE to {}", value);
        return Errno::SUCCESS;
    default:
        UNIMPLEMENTED_MSG("Unimplemented optname={}", optname);
        return Errno::SUCCESS;
    }
}

Errno BSD_USA::ShutdownImpl(s32 fd, s32 how) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return Errno::BADF;
    }
    const Network::ShutdownHow host_how = Translate(static_cast<ShutdownHow>(how));
    return Translate(descriptor->socket->Shutdown(host_how));
}

std::pair<s32, Errno> BSD_USA::RecvImpl(s32 fd, u32 flags, std::vector<u8>& message) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    // Apply flags
    using Network::FLAG_MSG_DONTWAIT;
    const bool dont_wait = (flags & FLAG_MSG_DONTWAIT) != 0 && SetDontWait(fd, *descriptor, true);
    flags &= ~FLAG_MSG_DONTWAIT;

    const auto [ret, bsd_errno] = Translate(descriptor->socket->Recv(flags, message));

    // Restore original state
    if (dont_wait) {
        SetDontWait(fd, *descriptor, false);
    }

    return {ret, bsd_errno};
}

std::pair<s32, Errno> BSD_USA::RecvFromImpl(s32 fd, u32 flags, std::vector<u8>& message,
                                        std::vector<u8>& addr) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    Network::SockAddrIn addr_in{};
    Network::SockAddrIn* p_addr_in = nullptr;
    if (descriptor->is_connection_based) {
        // Connection based file descriptors (e.g. TCP) zero addr
        addr.clear();
    } else {
        p_addr_in = &addr_in;
    }

    // Apply flags
    using Network::FLAG_MSG_DONTWAIT;
    const bool dont_wait = (flags & FLAG_MSG_DONTWAIT) != 0 && SetDontWait(fd, *descriptor, true);
    flags &= ~FLAG_MSG_DONTWAIT;

    const auto [ret, bsd_errno] =
        Translate(descriptor->socket->RecvFrom(flags, message, p_addr_in));

    // Restore original state
    if (dont_wait) {
        SetDontWait(fd, *descriptor, false);
    }

    if (p_addr_in) {
        if (ret < 0) {
            addr.clear();
        } else {
            ASSERT(addr.size() >= 16);
            const SockAddrIn result = Translate(addr_in);
            PutValue(addr, result);
        }
    }

    return {ret, bsd_errno};
}

std::pair<s32, Errno> BSD_USA::SendImpl(s32 fd, u32 flags, std::span<const u8> message) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }
    return Translate(descriptor->socket->Send(message, flags));
}

std::pair<s32, Errno> BSD_USA::SendToImpl(s32 fd, u32 flags, std::span<const u8> message,
                                      std::span<const u8> addr) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    Network::SockAddrIn addr_in;
    Network::SockAddrIn* p_addr_in = nullptr;
    if (!addr.empty()) {
        ASSERT(addr.size() >= 16);
        auto guest_addr_in = GetValue<SockAddrIn>(addr);
        addr_in = Translate(guest_addr_in);
        p_addr_in = &addr_in;
    }

    return Translate(descriptor->socket->SendTo(flags, message, p_addr_in));
}

std::pair<s32, Errno> BSD_USA::SendMMsgImpl(s32 fd, u32 vlen, u32 flags,
                                            std::vector<u8>& messages) {
    if (vlen == 0) {
        return {0, Errno::SUCCESS};
    }
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    // MSG_DONTWAIT is applied by switching the socket for the call; MSG_NOSIGNAL asks for nothing.
    // Any other flag would change what is sent, so it fails the call before any.
    using Network::FLAG_MSG_DONTWAIT;
    if ((flags & ~(FLAG_MSG_DONTWAIT | FLAG_MSG_NOSIGNAL)) != 0) {
        LOG_WARNING(Service, "SendMMsg flags={:#x} are not supported, fd={}", flags, fd);
        return {-1, Errno::OPNOTSUPP};
    }
    const bool dont_wait = (flags & FLAG_MSG_DONTWAIT) != 0 && SetDontWait(fd, *descriptor, true);

    // Layout: a header byte the system ignores, then the messages (see MessageParser).
    MessageParser parser{messages};
    std::pair<s32, Errno> result{0, Errno::SUCCESS};
    u32 sent = 0;
    if (!parser.Take(1)) {
        result = {-1, Errno::INVAL};
    }
    std::vector<std::span<u8>> iovs;
    std::vector<u8> gathered;
    for (; result.first == 0 && sent < vlen; ++sent) {
        const auto fields = parser.TakeMessage(iovs);
        if (!fields) {
            result = {-1, Errno::INVAL};
            break;
        }
        if (!fields->control.empty()) {
            LOG_WARNING(Service, "SendMMsg control data is not supported, fd={}", fd);
            result = {-1, Errno::OPNOTSUPP};
            break;
        }

        // A single iov is sent in place; several are gathered into one buffer.
        std::span<const u8> data;
        if (iovs.size() == 1) {
            data = iovs.front();
        } else {
            gathered.clear();
            for (const std::span<u8> iov : iovs) {
                gathered.insert(gathered.end(), iov.begin(), iov.end());
            }
            data = gathered;
        }

        const auto [ret, send_errno] = fields->name.empty()
                                           ? SendImpl(fd, 0, data)
                                           : SendToImpl(fd, 0, data, fields->name);
        if (ret < 0) {
            result = {-1, send_errno};
            break;
        }
        PutValue(fields->msg_len, static_cast<u32>(ret));
        // A stream that took only part of a message ends the batch, as sendmmsg does.
        if (static_cast<size_t>(ret) < data.size()) {
            ++sent;
            break;
        }
    }

    if (dont_wait) {
        SetDontWait(fd, *descriptor, false);
    }
    // As sendmmsg, a failure after the first message reports the messages already sent.
    if (sent > 0 && result.first < 0) {
        return {static_cast<s32>(sent), Errno::SUCCESS};
    }
    if (result.first < 0) {
        return result;
    }
    return {static_cast<s32>(sent), Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::RecvMMsgImpl(s32 fd, u32 vlen, u32 flags,
                                            std::vector<u8>& messages) {
    if (vlen == 0) {
        return {0, Errno::SUCCESS};
    }
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }

    // MSG_PEEK goes to the receives, and MSG_DONTWAIT and MSG_WAITFORONE decide which of them may
    // wait. Any other flag would change what is received, so it fails the call before any.
    using Network::FLAG_MSG_DONTWAIT;
    using Network::FLAG_MSG_PEEK;
    if ((flags & ~(FLAG_MSG_PEEK | FLAG_MSG_DONTWAIT | FLAG_MSG_WAITFORONE)) != 0) {
        LOG_WARNING(Service, "RecvMMsg flags={:#x} are not supported, fd={}", flags, fd);
        return {-1, Errno::OPNOTSUPP};
    }

    // The request has SendMMsg's layout. Each message's iovs are the buffers its data is received
    // into; the name, control data, msg_flags and msg_len are written by the reply.
    struct Message {
        SerializedMessage fields;
        std::vector<std::span<u8>> iovs;
        size_t capacity = 0;
    };
    MessageParser parser{messages};
    if (!parser.Take(1)) {
        return {-1, Errno::INVAL};
    }
    // Each message takes at least its size fields from the buffer, so a vlen past what the buffer
    // holds fails the parse instead of growing this past the buffer's size.
    std::vector<Message> parsed;
    for (u32 index = 0; index < vlen; ++index) {
        Message& message = parsed.emplace_back();
        const auto fields = parser.TakeMessage(message.iovs);
        if (!fields) {
            return {-1, Errno::INVAL};
        }
        message.fields = *fields;
        for (const std::span<u8> iov : message.iovs) {
            message.capacity += iov.size();
        }
    }

    // The reply serializes the received messages in the request's layout, with the name cut to
    // the source address and no control data.
    std::vector<u8> reply;
    reply.reserve(messages.size());
    reply.push_back(messages.front());
    const auto append = [&reply](const void* bytes, size_t size) {
        const u8* const begin = static_cast<const u8*>(bytes);
        reply.insert(reply.end(), begin, begin + size);
    };

    u32 received = 0;
    Errno error = Errno::SUCCESS;
    for (; received < vlen; ++received) {
        const Message& message = parsed[received];
        // The first receive follows the caller's flags; later ones return what has arrived
        // without waiting, so a batch ends at the first empty receive.
        u32 receive_flags = flags & (FLAG_MSG_PEEK | FLAG_MSG_DONTWAIT);
        if (received > 0) {
            receive_flags |= FLAG_MSG_DONTWAIT;
        }

        std::vector<u8> data(message.capacity);
        std::vector<u8> source;
        std::pair<s32, Errno> result;
        if (descriptor->is_connection_based) {
            result = RecvImpl(fd, receive_flags, data);
        } else {
            source.resize(sizeof(SockAddrIn));
            result = RecvFromImpl(fd, receive_flags, data, source);
        }
        if (result.first < 0) {
            error = result.second;
            break;
        }
        data.resize((std::min)(data.size(), static_cast<size_t>(result.first)));

        // Scatter the data over the message's iovs.
        size_t copied = 0;
        for (const std::span<u8> iov : message.iovs) {
            const size_t count = (std::min)(iov.size(), data.size() - copied);
            std::memcpy(iov.data(), data.data() + copied, count);
            copied += count;
        }

        // The source address as the kernel puts it, cut to the name buffer; none for a stream.
        u32 name_size = 0;
        if (!source.empty()) {
            // A host IPv4 source takes 16 bytes, as in a sockaddr_in.
            name_size = static_cast<u32>((std::min)(message.fields.name.size(), size_t{16}));
        }
        append(&name_size, sizeof(name_size));
        append(source.data(), name_size);

        const u32 iov_count = static_cast<u32>(message.iovs.size());
        append(&iov_count, sizeof(iov_count));
        for (const std::span<u8> iov : message.iovs) {
            const u64 iov_size = iov.size();
            append(&iov_size, sizeof(iov_size));
            append(iov.data(), iov.size());
        }

        // Control size, msg_flags and msg_len.
        const std::array<u32, 3> trailer{0, 0, static_cast<u32>(result.first)};
        append(trailer.data(), sizeof(trailer));

        // A receive that got nothing from a closed stream ends the batch.
        if (result.first == 0) {
            ++received;
            break;
        }
    }

    // As recvmmsg, a failure after the first message reports the messages already received.
    if (received == 0) {
        return {-1, error != Errno::SUCCESS ? error : Errno::AGAIN};
    }
    messages = std::move(reply);
    return {static_cast<s32>(received), Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::EventFdImpl(u64 initval, u32 flags) {
    constexpr u32 known_flags = EVENT_FD_FLAG_SEMAPHORE | EVENT_FD_FLAG_NONBLOCK;
    if ((flags & ~known_flags) != 0) {
        LOG_WARNING(Service, "Ignoring unknown eventfd flags={:#x}", flags & ~known_flags);
    }
    if ((flags & EVENT_FD_FLAG_SEMAPHORE) != 0) {
        LOG_WARNING(Service, "(STUBBED) eventfd semaphore mode, reads return the whole counter");
    }

    auto socket = std::make_shared<Network::Socket>();
    if (const Network::Errno host_errno = OpenSignalSocket(*socket);
        host_errno != Network::Errno::SUCCESS) {
        return {-1, Translate(host_errno)};
    }
    if (initval != 0) {
        if (const auto result = socket->Send(
                std::span<const u8>{reinterpret_cast<const u8*>(&initval), sizeof(initval)}, 0);
            result.first < 0) {
            return {-1, Translate(result.second)};
        }
    }

    std::scoped_lock lock{file_descriptors_mutex};
    const s32 fd = FindFreeFileDescriptorHandle();
    if (fd < 0) {
        LOG_ERROR(Service, "No more file descriptors available");
        return {-1, Errno::MFILE};
    }
    file_descriptors[fd] = FileDescriptor{
        .socket = std::move(socket),
        .flags = (flags & EVENT_FD_FLAG_NONBLOCK) != 0 ? static_cast<s32>(Network::FLAG_O_NONBLOCK)
                                                       : 0,
        .is_connection_based = false,
        .is_event_fd = true,
    };

    LOG_INFO(Service, "New eventfd fd={}", fd);
    return {fd, Errno::SUCCESS};
}

std::pair<s32, Errno> BSD_USA::ReadImpl(s32 fd, std::vector<u8>& message) {
    const auto descriptor = CopyDescriptor(fd);
    if (!descriptor) {
        return {-1, Errno::BADF};
    }
    // On a socket, read is recv without flags.
    if (!descriptor->is_event_fd) {
        return RecvImpl(fd, 0, message);
    }
    if (message.size() < sizeof(u64)) {
        return {-1, Errno::INVAL};
    }

    // An eventfd read takes the sum of what was written. Each write is one queued datagram, so
    // take them all; with none queued a nonblocking eventfd fails with EAGAIN and a blocking one
    // waits for the first.
    u64 total = 0;
    bool got = false;
    for (;;) {
        // Poll first: fcntl may have made the host socket blocking, and the queue must not wait.
        std::vector<Network::PollFD> ready{Network::PollFD{
            .socket = descriptor->socket.get(),
            .events = Network::PollEvents::In,
            .revents = Network::PollEvents{},
        }};
        const auto poll_err = Network::Poll(ready, 0).second;
        const bool readable = poll_err == Network::Errno::SUCCESS &&
                              True(ready[0].revents & Network::PollEvents::In);
        std::vector<u8> datagram(sizeof(u64));
        const auto [ret, recv_errno] =
            readable ? Translate(descriptor->socket->Recv(0, datagram))
                     : std::pair<s32, Errno>{-1, Errno::AGAIN};
        if (ret >= static_cast<s32>(sizeof(u64))) {
            u64 value = 0;
            std::memcpy(&value, datagram.data(), sizeof(value));
            total += value;
            got = true;
            continue;
        }
        if (got) {
            break;
        }
        if (recv_errno != Errno::AGAIN) {
            return {-1, recv_errno};
        }
        // Read the flags now: fcntl may have changed them since the copy.
        s32 current_flags = descriptor->flags;
        {
            std::scoped_lock lock{file_descriptors_mutex};
            const auto& entry = file_descriptors[fd];
            if (entry && entry->socket == descriptor->socket) {
                current_flags = entry->flags;
            }
        }
        if ((current_flags & Network::FLAG_O_NONBLOCK) != 0) {
            return {-1, Errno::AGAIN};
        }
        std::vector<Network::PollFD> host_pollfds{Network::PollFD{
            .socket = descriptor->socket.get(),
            .events = Network::PollEvents::In,
            .revents = Network::PollEvents{},
        }};
        const auto poll_result = Network::Poll(host_pollfds, -1);
        if (poll_result.second != Network::Errno::SUCCESS) {
            return {-1, Translate(poll_result.second)};
        }
    }

    message.resize(sizeof(u64));
    std::memcpy(message.data(), &total, sizeof(total));
    return {static_cast<s32>(sizeof(u64)), Errno::SUCCESS};
}

Errno BSD_USA::CloseImpl(s32 fd) {
    std::shared_ptr<Network::SocketBase> socket;
    {
        // Free the slot first, so of two threads closing the same fd only one closes the socket.
        // Like POSIX close(), the fd is released even if closing the socket fails.
        std::scoped_lock lock{file_descriptors_mutex};
        if (!IsFileDescriptorValid(fd)) {
            return Errno::BADF;
        }
        if (!file_descriptors[fd]->socket) {
            LOG_WARNING(Service, "Uninitialized socket");
            return Errno::BADF;
        }
        socket = std::move(file_descriptors[fd]->socket);
        file_descriptors[fd].reset();
    }

    LOG_INFO(Service, "Close socket fd={}", fd);
    return Translate(socket->Close());
}

std::variant<s32, Errno> BSD_USA::DuplicateSocketImpl(s32 fd) {
    std::scoped_lock lock{file_descriptors_mutex};
    if (!IsFileDescriptorValid(fd) || !file_descriptors[fd]->socket) {
        return Errno::BADF;
    }

    const s32 new_fd = FindFreeFileDescriptorHandle();
    if (new_fd < 0) {
        LOG_ERROR(Service, "No more file descriptors available");
        return Errno::MFILE;
    }

    file_descriptors[new_fd] = FileDescriptor{
        .socket = file_descriptors[fd]->socket,
        .flags = file_descriptors[fd]->flags,
        .is_connection_based = file_descriptors[fd]->is_connection_based,
    };
    return new_fd;
}

std::optional<std::shared_ptr<Network::SocketBase>> BSD_USA::GetSocket(s32 fd) {
    if (auto descriptor = CopyDescriptor(fd)) {
        return std::move(descriptor->socket);
    }
    return std::nullopt;
}

std::optional<BSD_USA::FileDescriptor> BSD_USA::CopyDescriptor(s32 fd) {
    // The copy holds a reference to the socket, so a close on another bsd thread cannot destroy
    // it while the caller uses it
    std::scoped_lock lock{file_descriptors_mutex};
    if (!IsFileDescriptorValid(fd)) {
        return std::nullopt;
    }
    if (!file_descriptors[fd]->socket) {
        LOG_WARNING(Service, "Uninitialized socket");
        return std::nullopt;
    }
    return file_descriptors[fd];
}

s32 BSD_USA::FindFreeFileDescriptorHandle() noexcept {
    for (s32 fd = 0; fd < static_cast<s32>(file_descriptors.size()); ++fd) {
        if (!file_descriptors[fd]) {
            return fd;
        }
    }
    return -1;
}

bool BSD_USA::SetDontWait(s32 fd, const FileDescriptor& descriptor, bool enable) {
    // Read the current flags, not the copy: fcntl may have changed them during the receive
    std::scoped_lock lock{file_descriptors_mutex};
    const auto& entry = file_descriptors[fd];
    const s32 current_flags =
        entry && entry->socket == descriptor.socket ? entry->flags : descriptor.flags;
    if ((current_flags & Network::FLAG_O_NONBLOCK) != 0) {
        return false;
    }
    descriptor.socket->SetNonBlock(enable);
    return true;
}

bool BSD_USA::IsFileDescriptorValid(s32 fd) const noexcept {
    if (fd >= static_cast<s32>(MAX_FD) || fd < 0) {
        LOG_ERROR(Service, "Invalid file descriptor handle={}", fd);
        return false;
    }
    if (!file_descriptors[fd]) {
        LOG_ERROR(Service, "File descriptor handle={} is not allocated", fd);
        return false;
    }
    return true;
}

void BSD_USA::BuildErrnoResponse(HLERequestContext& ctx, Errno bsd_errno) const noexcept {
    IPC::ResponseBuilder rb{ctx, 4};

    rb.Push(ResultSuccess);
    rb.Push<s32>(bsd_errno == Errno::SUCCESS ? 0 : -1);
    rb.PushEnum(bsd_errno);
}

void BSD_USA::OnProxyPacketReceived(const Network::ProxyPacket& packet) {
    // Runs on the room thread. The copies keep each socket alive if a bsd thread closes it, so
    // the bsd threads do not wait for the decompression below. Only sockets that accept the
    // packet are collected, so an unwanted packet is never decompressed.
    std::array<std::shared_ptr<Network::SocketBase>, MAX_FD> sockets{};
    size_t num_sockets = 0;
    {
        std::scoped_lock lock{file_descriptors_mutex};
        for (const auto& descriptor : file_descriptors) {
            if (!descriptor.has_value() || !descriptor->socket) {
                continue;
            }
            // A duplicated fd shares its socket, which must still get each packet only once
            const auto sockets_end = sockets.begin() + num_sockets;
            if (std::find(sockets.begin(), sockets_end, descriptor->socket) == sockets_end &&
                descriptor->socket->AcceptsProxyPacket(packet)) {
                sockets[num_sockets++] = descriptor->socket;
            }
        }
    }
    if (num_sockets == 0) {
        return;
    }

    // Decompress once for all sockets that share the port. The room does not check the frame, so
    // drop a malformed or oversized one instead of throwing on the room thread.
    auto data = Common::Compression::TryDecompressDataZSTD(packet.data, MAX_ROOM_PACKET_SIZE);
    if (!data) {
        LOG_WARNING(Service, "Dropped a room packet with an invalid or oversized payload");
        return;
    }
    const Network::ProxyPacket decompressed{
        .local_endpoint = packet.local_endpoint,
        .remote_endpoint = packet.remote_endpoint,
        .protocol = packet.protocol,
        .broadcast = packet.broadcast,
        .data = std::move(*data),
    };
    for (size_t i = 0; i < num_sockets; ++i) {
        sockets[i]->HandleProxyPacket(decompressed);
    }
}

BSD_USA::BSD_USA(Core::System& system_, const char* name, bool is_user_)
    : ServiceFramework{system_, name}
    , is_user{is_user_} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, &BSD_USA::RegisterClient, "RegisterClient"},
        {1, &BSD_USA::StartMonitoring, "StartMonitoring"},
        {2, &BSD_USA::Socket, "Socket"},
        {3, &BSD_USA::SocketExempt, "SocketExempt"},
        {4, nullptr, "Open"},
        {5, &BSD_USA::Select, "Select"},
        {6, &BSD_USA::Poll, "Poll"},
        {7, nullptr, "Sysctl"},
        {8, &BSD_USA::Recv, "Recv"},
        {9, &BSD_USA::RecvFrom, "RecvFrom"},
        {10, &BSD_USA::Send, "Send"},
        {11, &BSD_USA::SendTo, "SendTo"},
        {12, &BSD_USA::Accept, "Accept"},
        {13, &BSD_USA::Bind, "Bind"},
        {14, &BSD_USA::Connect, "Connect"},
        {15, &BSD_USA::GetPeerName, "GetPeerName"},
        {16, &BSD_USA::GetSockName, "GetSockName"},
        {17, &BSD_USA::GetSockOpt, "GetSockOpt"},
        {18, &BSD_USA::Listen, "Listen"},
        {19, nullptr, "Ioctl"},
        {20, &BSD_USA::Fcntl, "Fcntl"},
        {21, &BSD_USA::SetSockOpt, "SetSockOpt"},
        {22, &BSD_USA::Shutdown, "Shutdown"},
        {23, nullptr, "ShutdownAllSockets"},
        {24, &BSD_USA::Write, "Write"},
        {25, &BSD_USA::Read, "Read"},
        {26, &BSD_USA::Close, "Close"},
        {27, &BSD_USA::DuplicateSocket, "DuplicateSocket"},
        {28, nullptr, "GetResourceStatistics"},
        {29, &BSD_USA::RecvMMsg, "RecvMMsg"}, //3.0.0+
        {30, &BSD_USA::SendMMsg, "SendMMsg"}, //3.0.0+
        {31, &BSD_USA::EventFd, "EventFd"}, //7.0.0+
        {32, nullptr, "RegisterResourceStatisticsName"}, //7.0.0+
        {33, nullptr, "RegisterClientShared"}, //10.0.0+
        {34, nullptr, "GetSocketStatistics"}, //15.0.0+
        {35, nullptr, "NifIoctl"}, //17.0.0+
        {36, &BSD_USA::Unknown36, "Unknown36"}, //18.0.0+
        {37, nullptr, "Unknown37"}, //18.0.0+
        {38, nullptr, "Unknown38"}, //18.0.0+
        {39, nullptr, "Unknown39"}, //20.0.0+
        {40, nullptr, "Unknown40"}, //20.0.0+
        {41, nullptr, "Unknown41"}, //21.0.0+
        {42, nullptr, "Unknown42"}, //21.0.0+
        {43, nullptr, "Unknown43"}, //21.0.0+
        {200, nullptr, "SetThreadCoreMask"}, //15.0.0+
        {201, nullptr, "GetThreadCoreMask"}, //15.0.0+
    };
    // clang-format on

    RegisterHandlers(functions);

    std::scoped_lock lock{proxy_binding_mutex};
    if (proxy_binding_count++ != 0) {
        return;
    }
    if (auto room_member = Network::GetRoomMember().lock()) {
        proxy_packet_received =
            room_member->BindOnProxyPacketReceived(&BSD_USA::OnProxyPacketReceived);
    } else {
        LOG_ERROR(Service, "Network isn't initialized");
    }
}

BSD_USA::~BSD_USA() {
    std::scoped_lock lock{proxy_binding_mutex};
    if (--proxy_binding_count != 0) {
        return;
    }
    if (auto room_member = Network::GetRoomMember().lock()) {
        room_member->Unbind(proxy_packet_received);
    }
    proxy_packet_received.reset();
}

std::unique_lock<std::mutex> BSD_USA::LockService() noexcept {
    return {};
}

BSDCFG::BSDCFG(Core::System& system_, const char *name)
    : ServiceFramework{system_, name} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, nullptr, "SetIfUp"},
        {1, nullptr, "SetIfUpWithEvent"},
        {2, nullptr, "CancelIf"},
        {3, nullptr, "SetIfDown"},
        {4, nullptr, "GetIfState"},
        {5, nullptr, "DhcpRenew"},
        {6, nullptr, "AddStaticArpEntry"},
        {7, nullptr, "RemoveArpEntry"},
        {8, nullptr, "LookupArpEntry"},
        {9, nullptr, "LookupArpEntry2"},
        {10, nullptr, "ClearArpEntries"},
        {11, nullptr, "ClearArpEntries2"},
        {12, nullptr, "PrintArpEntries"},
        {13, nullptr, "Unknown13"},
        {14, nullptr, "Unknown14"},
        {15, nullptr, "Unknown15"},
    };
    // clang-format on

    RegisterHandlers(functions);
}

BSDCFG::~BSDCFG() = default;

BSD_NU::BSD_NU(Core::System& system_)
    : ServiceFramework{system_, "bsd:nu"} {
    // clang-format off
    static const FunctionInfo functions[] = {
        {0, nullptr, "CreateUserService"},
    };
    // clang-format on
    RegisterHandlers(functions);
}

BSD_NU::~BSD_NU() = default;

} // namespace Service::Sockets
