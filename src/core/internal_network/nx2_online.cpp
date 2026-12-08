// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>

#include "common/logging.h"
#include "core/internal_network/nx2_online.h"

namespace Network::Nx2Online {
namespace {

struct Settings {
    std::vector<std::string> hosts;
    std::optional<std::pair<IPv4Address, u16>> server;
    bool loopback_only = false;
    std::vector<u8> ca_der;
};

std::string Lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string_view Trim(std::string_view text) {
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
        text.remove_prefix(1);
    }
    while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
        text.remove_suffix(1);
    }
    return text;
}

std::optional<std::pair<IPv4Address, u16>> ParseServer(const std::string& text) {
    unsigned a, b, c, d, port;
    char tail;
    if (std::sscanf(text.c_str(), "%u.%u.%u.%u:%u%c", &a, &b, &c, &d, &port, &tail) != 5 ||
        a > 255 || b > 255 || c > 255 || d > 255 || port == 0 || port > 65535) {
        return std::nullopt;
    }
    return std::pair{IPv4Address{static_cast<u8>(a), static_cast<u8>(b), static_cast<u8>(c),
                                 static_cast<u8>(d)},
                     static_cast<u16>(port)};
}

int Base64Value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    return c == '+' ? 62 : c == '/' ? 63 : -1;
}

// Returns the DER of a PEM "CERTIFICATE" block, or the input itself when it is not PEM.
std::vector<u8> ToDer(std::vector<u8> data) {
    const std::string text(data.begin(), data.end());
    const auto begin = text.find("-----BEGIN CERTIFICATE-----");
    if (begin == std::string::npos) {
        return data;
    }
    const auto body = begin + std::string_view("-----BEGIN CERTIFICATE-----").size();
    const auto end = text.find("-----END CERTIFICATE-----", body);
    if (end == std::string::npos) {
        return {};
    }
    std::vector<u8> der;
    u32 accumulator = 0;
    int bits = 0;
    for (size_t i = body; i < end; i++) {
        const int value = Base64Value(static_cast<unsigned char>(text[i]));
        if (value < 0) continue;
        accumulator = (accumulator << 6) | static_cast<u32>(value);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            der.push_back(static_cast<u8>((accumulator >> bits) & 0xFF));
        }
    }
    return der;
}

Settings Load() {
    Settings settings;
    const char* hosts = std::getenv("EDEN_NX2_ONLINE_HOSTS");
    if (hosts == nullptr || *hosts == '\0') {
        return settings;
    }
    std::string_view rest(hosts);
    while (!rest.empty()) {
        const auto comma = rest.find(',');
        const auto name = Trim(rest.substr(0, comma));
        if (!name.empty()) {
            settings.hosts.push_back(Lower(name));
        }
        rest = comma == std::string_view::npos ? std::string_view{} : rest.substr(comma + 1);
    }
    if (const char* server = std::getenv("EDEN_NX2_ONLINE_SERVER")) {
        settings.server = ParseServer(server);
        if (!settings.server) {
            LOG_WARNING(Network, "EDEN_NX2_ONLINE_SERVER is not ip:port, ignored");
        }
    }
    if (const char* loopback = std::getenv("EDEN_NX2_LOOPBACK_ONLY")) {
        settings.loopback_only = loopback[0] != '\0' && loopback[0] != '0';
    }
    if (const char* ca = std::getenv("EDEN_NX2_ONLINE_CA"); ca != nullptr && *ca != '\0') {
        std::ifstream file(ca, std::ios::binary);
        settings.ca_der = ToDer({std::istreambuf_iterator<char>(file), {}});
        if (settings.ca_der.empty()) {
            LOG_WARNING(Network, "EDEN_NX2_ONLINE_CA could not be read, ignored");
        }
    }
    LOG_INFO(Network, "NX2 online mode: {} host(s), server redirect {}, loopback only {}, CA {}",
             settings.hosts.size(), settings.server ? "on" : "off", settings.loopback_only,
             !settings.ca_der.empty());
    return settings;
}

const Settings& Get() {
    static const Settings settings = Load();
    return settings;
}

} // namespace

bool IsOnlineHost(std::string_view host) {
    const auto& hosts = Get().hosts;
    if (hosts.empty()) {
        return false;
    }
    std::string name = Lower(host);
    while (!name.empty() && name.back() == '.') {
        name.pop_back();
    }
    return std::any_of(hosts.begin(), hosts.end(), [&name](const std::string& entry) {
        return name == entry ||
               (name.size() > entry.size() && name.ends_with(entry) &&
                name[name.size() - entry.size() - 1] == '.');
    });
}

bool LoopbackOnly() {
    return Get().loopback_only;
}

bool IsLoopback(const IPv4Address& ip) {
    return ip[0] == 127;
}

std::optional<std::pair<IPv4Address, u16>> RedirectServer() {
    return Get().server;
}

const std::vector<u8>& CaCertificateDer() {
    return Get().ca_der;
}

} // namespace Network::Nx2Online
