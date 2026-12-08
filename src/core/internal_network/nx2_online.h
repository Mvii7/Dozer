// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/socket_types.h"

namespace Network::Nx2Online {

// Switches read from the environment (set by a launcher):
//   EDEN_NX2_ONLINE_HOSTS=a.com,b.net  these names (and subdomains) resolve to 127.0.0.1 and are
//                                      exempt from the console-name block list
//   EDEN_NX2_ONLINE_SERVER=ip:port     TCP connects to 127.0.0.1:443 go here instead
//   EDEN_NX2_ONLINE_CA=<file>          DER or PEM certificate trusted for TLS and the guest cert store
//   EDEN_NX2_LOOPBACK_ONLY=1           names outside the list fail to resolve, non-loopback traffic
//                                      is refused

/// True when `host` is one of the configured names or a subdomain of one.
bool IsOnlineHost(std::string_view host);

bool LoopbackOnly();

bool IsLoopback(const IPv4Address& ip);

/// Address connects to 127.0.0.1:443 are redirected to, if configured.
std::optional<std::pair<IPv4Address, u16>> RedirectServer();

/// DER bytes of the configured CA certificate, if any.
const std::vector<u8>& CaCertificateDer();

} // namespace Network::Nx2Online
