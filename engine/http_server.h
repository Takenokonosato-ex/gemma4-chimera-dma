// http_server.h - Lightweight, zero-dependency Winsock2 OpenAI-Compatible HTTP/1.1 + SSE Server
// Supports:
//   GET  /health
//   GET  /stats
//   GET  /v1/models
//   POST /v1/chat/completions  (stream: true SSE & stream: false JSON)
//   POST /v1/completions       (stream: true SSE & stream: false JSON)
//   POST /tokenize
//   OPTIONS *                  (full CORS preflight)
#pragma once

#define NOMINMAX
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <functional>
#include <thread>
#include <sstream>
#include <iomanip>
#include <ctime>

#pragma comment(lib, "ws2_32.lib")

// ============================================================================
// Minimal UTF-8-Safe JSON Helpers (no external dependencies)
// ============================================================================
namespace minijson {

inline std::string Escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

inline void SkipWs(const std::string& s, size_t& i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
}

inline void AppendUtf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
}

inline bool ParseString(const std::string& s, size_t& i, std::string& out) {
    SkipWs(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"':  out.push_back('"');  break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        uint32_t cp = (uint32_t)strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        // Handle UTF-16 surrogate pairs (\uD800..\uDBFF + \uDC00..\uDFFF)
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i+1] == 'u') {
                            uint32_t lo = (uint32_t)strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16);
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                i += 6;
                            }
                        }
                        AppendUtf8(out, cp);
                    }
                    break;
                default: out.push_back(e); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return false;
}

inline void SkipValue(const std::string& s, size_t& i) {
    SkipWs(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') { std::string tmp; ParseString(s, i, tmp); return; }
    if (s[i] == '{' || s[i] == '[') {
        char open = s[i], close = (open == '{') ? '}' : ']';
        int depth = 1; i++;
        while (i < s.size() && depth > 0) {
            if (s[i] == '"') { std::string tmp; ParseString(s, i, tmp); }
            else {
                if (s[i] == open) depth++;
                else if (s[i] == close) depth--;
                i++;
            }
        }
        return;
    }
    while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') i++;
}

struct ChatMessage {
    std::string role;
    std::string content;
};

struct CompletionRequest {
    std::string model = "gemma4-31b";
    std::string prompt;
    std::vector<ChatMessage> messages;
    int max_tokens = 256;
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 64;
    float repetition_penalty = 1.05f;
    bool stream = false;
    bool enable_thinking = false;
    std::vector<std::string> stop;
    bool is_chat = true;
};

inline bool ParseCompletionRequest(const std::string& body, bool isChat, CompletionRequest& req) {
    req.is_chat = isChat;
    size_t i = 0;
    SkipWs(body, i);
    if (i >= body.size() || body[i] != '{') return false;
    i++;
    while (i < body.size()) {
        SkipWs(body, i);
        if (i >= body.size() || body[i] == '}') break;
        if (body[i] == ',') { i++; continue; }
        std::string key;
        if (!ParseString(body, i, key)) break;
        SkipWs(body, i);
        if (i >= body.size() || body[i] != ':') break;
        i++;
        SkipWs(body, i);

        if (key == "model") {
            ParseString(body, i, req.model);
        } else if (key == "prompt") {
            ParseString(body, i, req.prompt);
        } else if (key == "max_tokens" || key == "max_completion_tokens" || key == "n_predict") {
            char* endp = nullptr;
            req.max_tokens = (int)strtol(body.c_str() + i, &endp, 10);
            if (endp) i = (size_t)(endp - body.c_str());
        } else if (key == "temperature") {
            char* endp = nullptr;
            req.temperature = strtof(body.c_str() + i, &endp);
            if (endp) i = (size_t)(endp - body.c_str());
        } else if (key == "top_p") {
            char* endp = nullptr;
            req.top_p = strtof(body.c_str() + i, &endp);
            if (endp) i = (size_t)(endp - body.c_str());
        } else if (key == "top_k") {
            char* endp = nullptr;
            req.top_k = (int)strtol(body.c_str() + i, &endp, 10);
            if (endp) i = (size_t)(endp - body.c_str());
        } else if (key == "repetition_penalty") {
            char* endp = nullptr;
            req.repetition_penalty = strtof(body.c_str() + i, &endp);
            if (endp) i = (size_t)(endp - body.c_str());
        } else if (key == "stream") {
            if (body.compare(i, 4, "true") == 0) { req.stream = true; i += 4; }
            else if (body.compare(i, 5, "false") == 0) { req.stream = false; i += 5; }
            else SkipValue(body, i);
        } else if (key == "enable_thinking") {
            if (body.compare(i, 4, "true") == 0) { req.enable_thinking = true; i += 4; }
            else if (body.compare(i, 5, "false") == 0) { req.enable_thinking = false; i += 5; }
            else SkipValue(body, i);
        } else if (key == "stop") {
            if (i < body.size() && body[i] == '"') {
                std::string s; ParseString(body, i, s);
                if (!s.empty()) req.stop.push_back(s);
            } else if (i < body.size() && body[i] == '[') {
                i++;
                while (i < body.size()) {
                    SkipWs(body, i);
                    if (body[i] == ']') { i++; break; }
                    if (body[i] == ',') { i++; continue; }
                    std::string s;
                    if (ParseString(body, i, s) && !s.empty()) req.stop.push_back(s);
                    else SkipValue(body, i);
                }
            } else SkipValue(body, i);
        } else if (key == "messages" && i < body.size() && body[i] == '[') {
            i++;
            while (i < body.size()) {
                SkipWs(body, i);
                if (body[i] == ']') { i++; break; }
                if (body[i] == ',') { i++; continue; }
                if (body[i] == '{') {
                    i++;
                    ChatMessage msg;
                    while (i < body.size()) {
                        SkipWs(body, i);
                        if (body[i] == '}') { i++; break; }
                        if (body[i] == ',') { i++; continue; }
                        std::string mk;
                        if (!ParseString(body, i, mk)) break;
                        SkipWs(body, i);
                        if (i < body.size() && body[i] == ':') i++;
                        SkipWs(body, i);
                        if (mk == "role") {
                            ParseString(body, i, msg.role);
                        } else if (mk == "content") {
                            if (i < body.size() && body[i] == '"') {
                                ParseString(body, i, msg.content);
                            } else if (i < body.size() && body[i] == '[') {
                                // OpenAI multimodal array content: concatenate text parts
                                i++;
                                while (i < body.size()) {
                                    SkipWs(body, i);
                                    if (body[i] == ']') { i++; break; }
                                    if (body[i] == ',') { i++; continue; }
                                    if (body[i] == '{') {
                                        i++;
                                        while (i < body.size()) {
                                            SkipWs(body, i);
                                            if (body[i] == '}') { i++; break; }
                                            if (body[i] == ',') { i++; continue; }
                                            std::string pk;
                                            if (!ParseString(body, i, pk)) break;
                                            SkipWs(body, i);
                                            if (i < body.size() && body[i] == ':') i++;
                                            SkipWs(body, i);
                                            if (pk == "text") { std::string pt; ParseString(body, i, pt); msg.content += pt; }
                                            else SkipValue(body, i);
                                        }
                                    } else SkipValue(body, i);
                                }
                            } else SkipValue(body, i);
                        } else {
                            SkipValue(body, i);
                        }
                    }
                    req.messages.push_back(std::move(msg));
                } else SkipValue(body, i);
            }
        } else {
            SkipValue(body, i);
        }
    }
    return true;
}

} // namespace minijson

// UTF-8 streaming accumulator so multi-byte Japanese characters never split across SSE chunks!
struct Utf8StreamBuffer {
    std::string pending;

    std::string Push(const std::string& bytes) {
        pending += bytes;
        size_t validLen = 0;
        size_t i = 0;
        while (i < pending.size()) {
            unsigned char c = (unsigned char)pending[i];
            size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
            if (i + need <= pending.size()) {
                i += need;
                validLen = i;
            } else {
                break; // wait for remaining bytes of this UTF-8 char
            }
        }
        std::string ready = pending.substr(0, validLen);
        pending.erase(0, validLen);
        return ready;
    }

    std::string Flush() {
        std::string r = pending;
        pending.clear();
        return r;
    }
};

// ============================================================================
// Pure Winsock2 HTTP/1.1 Server with Real-Time SSE Streaming
// ============================================================================
class MiniHttpServer {
public:
    struct Request {
        std::string method;
        std::string path;
        std::string body;
        SOCKET sock = INVALID_SOCKET;
    };

    using Handler = std::function<void(const Request&)>;

    static bool SendAll(SOCKET s, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            int r = send(s, data + sent, (int)(len - sent), 0);
            if (r <= 0) return false;
            sent += (size_t)r;
        }
        return true;
    }

    static void SendJson(SOCKET s, int code, const std::string& json) {
        const char* status = (code == 200) ? "OK" : (code == 400) ? "Bad Request" : (code == 404) ? "Not Found" : "Error";
        std::ostringstream oss;
        oss << "HTTP/1.1 " << code << " " << status << "\r\n"
            << "Content-Type: application/json; charset=utf-8\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            << "Content-Length: " << json.size() << "\r\n"
            << "Connection: close\r\n\r\n"
            << json;
        std::string resp = oss.str();
        SendAll(s, resp.data(), resp.size());
    }

    static void SendCorsPreflight(SOCKET s) {
        const char* resp =
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n\r\n";
        SendAll(s, resp, strlen(resp));
    }

    static bool StartSse(SOCKET s) {
        const char* hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
            "Connection: close\r\n\r\n";
        return SendAll(s, hdr, strlen(hdr));
    }

    static bool SendSseData(SOCKET s, const std::string& payload) {
        std::string msg = "data: " + payload + "\n\n";
        return SendAll(s, msg.data(), msg.size());
    }

    bool ListenAndServe(const std::string& host, int port, Handler handler) {
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            fprintf(stderr, "[HTTP] WSAStartup failed\n");
            return false;
        }
        SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) { fprintf(stderr, "[HTTP] socket() failed\n"); return false; }

        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((u_short)port);
        if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
        else inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR) {
            fprintf(stderr, "[HTTP] bind(%s:%d) failed (err=%d)\n", host.c_str(), port, WSAGetLastError());
            closesocket(srv);
            return false;
        }
        if (listen(srv, 16) == SOCKET_ERROR) {
            fprintf(stderr, "[HTTP] listen() failed\n");
            closesocket(srv);
            return false;
        }

        printf("[HTTP] OpenAI-Compatible API Server listening on http://%s:%d\n", host.c_str(), port);
        printf("[HTTP] Endpoints: /v1/chat/completions, /v1/completions, /v1/models, /tokenize, /health, /stats\n");

        while (true) {
            SOCKET cli = accept(srv, nullptr, nullptr);
            if (cli == INVALID_SOCKET) continue;
            int nodelay = 1;
            setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
            std::thread([cli, handler]() {
                HandleClient(cli, handler);
                closesocket(cli);
            }).detach();
        }
        closesocket(srv);
        WSACleanup();
        return true;
    }

private:
    static void HandleClient(SOCKET cli, const Handler& handler) {
        std::string raw;
        char buf[8192];
        size_t headerEnd = std::string::npos;
        size_t contentLen = 0;

        while (true) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            raw.append(buf, n);
            if (headerEnd == std::string::npos) {
                headerEnd = raw.find("\r\n\r\n");
                if (headerEnd != std::string::npos) {
                    // Find Content-Length (case-insensitive)
                    std::string hdrs = raw.substr(0, headerEnd);
                    for (char& ch : hdrs) if (ch >= 'A' && ch <= 'Z') ch += 32;
                    size_t cl = hdrs.find("content-length:");
                    if (cl != std::string::npos) {
                        contentLen = (size_t)strtoull(hdrs.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (headerEnd != std::string::npos && raw.size() >= headerEnd + 4 + contentLen) break;
        }
        if (headerEnd == std::string::npos) return;

        size_t sp1 = raw.find(' ');
        size_t sp2 = raw.find(' ', sp1 + 1);
        if (sp1 == std::string::npos || sp2 == std::string::npos) return;

        Request req;
        req.method = raw.substr(0, sp1);
        req.path   = raw.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qpos = req.path.find('?');
        if (qpos != std::string::npos) req.path = req.path.substr(0, qpos);
        req.body = raw.substr(headerEnd + 4, contentLen);
        req.sock = cli;

        if (req.method == "OPTIONS") {
            SendCorsPreflight(cli);
            return;
        }
        handler(req);
    }
};
