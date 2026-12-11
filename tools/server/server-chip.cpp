#include "server-chip.h"

#include "log.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>
#include "hash/hash.h"

#include <algorithm>
#include <chrono>
#include <thread>

using json = nlohmann::ordered_json;

#define CHIP_INF(fmt, ...) LOG_INF("chip: " fmt, __VA_ARGS__)
#define CHIP_WRN(fmt, ...) LOG_WRN("chip: " fmt, __VA_ARGS__)

static constexpr int CHIP_PROTOCOL_MAJOR = 1;

static int64_t chip_now_us() {
    return ggml_time_us();
}

bool server_chip_async::wait_until(int64_t t_deadline_us) {
    std::unique_lock<std::mutex> lock(mtx);
    const int64_t left = std::max<int64_t>(0, t_deadline_us - chip_now_us());
    return cv.wait_for(lock, std::chrono::microseconds(left), [&]() { return done; });
}

static llama_token chip_find_token(const llama_vocab * vocab, const std::string & text) {
    const auto toks = common_tokenize(vocab, text, false, true);
    return toks.size() == 1 ? toks[0] : LLAMA_TOKEN_NULL;
}

bool server_chip::init(const common_params & params, const llama_vocab * vocab) {
    enabled    = params.chip_enabled;
    url        = params.chip_url;
    key        = params.chip_key;
    timeout_ms = params.chip_timeout_ms;
    min_text   = params.chip_min_text;
    max_calls  = params.chip_max_calls;
    tools      = params.chip_tools;

    if (!enabled) {
        return true;
    }

    tok_call_start = chip_find_token(vocab, "<tool_call>");
    tok_call_end   = chip_find_token(vocab, "</tool_call>");
    if (tok_call_end == LLAMA_TOKEN_NULL || tok_call_start == LLAMA_TOKEN_NULL) {
        CHIP_WRN("%s", "the vocabulary has no single <tool_call> / </tool_call> token, the chip is off\n");
        enabled = false;
        return false;
    }

    err_echo = common_tokenize(vocab, "\n= error: chip unavailable\n", false, false);
    limit_echo = common_tokenize(vocab, "\n= error: chip call limit reached (" + std::to_string(max_calls) + " per reply)\n", false, false);

    echo_template   = params.chip_echo_template; // frame_pre / frame_post are set by the server from the chat template
    tok_think_open  = chip_find_token(vocab, "<think>");
    tok_think_close = chip_find_token(vocab, "</think>");
    tok_turn_start  = chip_find_token(vocab, "<|im_start|>");

    eog_tokens.clear();
    if (min_text > 0) {
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        for (llama_token t = 0; t < n_vocab; t++) {
            if (llama_vocab_is_eog(vocab, t)) {
                eog_tokens.push_back(t);
            }
        }
    }

    std::string names;
    for (const auto & t : tools) {
        names += (names.empty() ? "" : ",") + t;
    }
    CHIP_INF("on, url = %s, timeout = %d ms, trigger = %d, tools = %s, key = %s, min text = %d (%zu eog tokens), max calls = %d\n",
            url.c_str(), timeout_ms, tok_call_end, names.c_str(), key.empty() ? "none" : "set", min_text, eog_tokens.size(), max_calls);

    std::string err;
    bool unreachable = false;
    if (!check_version(chip_now_us() + 1000LL*timeout_ms, err, unreachable)) {
        CHIP_WRN("service not ready at start (%s), will retry per call\n", err.c_str());
    }

    return true;
}

std::string server_chip::session_key(const std::string & chip_session, const std::vector<llama_token> & prompt) {
    if (!chip_session.empty()) {
        return chip_session;
    }
    if (prompt.empty()) {
        return "req:" + std::to_string(chip_now_us());
    }
    // ids as little-endian int32
    const size_t n = std::min<size_t>(prompt.size(), 512);
    std::vector<uint8_t> bytes(4*n);
    for (size_t i = 0; i < n; i++) {
        const uint32_t v = (uint32_t) prompt[i];
        bytes[4*i + 0] = (uint8_t) (v);
        bytes[4*i + 1] = (uint8_t) (v >> 8);
        bytes[4*i + 2] = (uint8_t) (v >> 16);
        bytes[4*i + 3] = (uint8_t) (v >> 24);
    }
    return "auto:" + hash_sha256_hex(bytes.data(), bytes.size());
}

std::string server_chip::echo_value(const std::string & echo_text) {
    std::string out;
    size_t pos = 0;
    while (pos <= echo_text.size()) {
        size_t end = echo_text.find('\n', pos);
        if (end == std::string::npos) {
            end = echo_text.size();
        }
        std::string line = echo_text.substr(pos, end - pos);
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.rfind("= ", 0) == 0) {
            line = line.substr(2);
        } else if (line == "=") {
            line.clear();
        }
        out += line + "\n";
        pos = end + 1;
    }
    const size_t a = out.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) {
        return "";
    }
    const size_t b = out.find_last_not_of(" \t\r\n");
    return out.substr(a, b - a + 1);
}

bool server_chip::render_frame(const common_chat_templates * tmpls, bool use_jinja, const std::map<std::string, std::string> & kwargs,
                               const std::string & tool, std::string & pre, std::string & post, std::string & err) {
    static const std::string mark  = "\x01chip-value\x01";
    static const std::string close = "</tool_call>";
    try {
        common_chat_templates_inputs in;
        in.use_jinja             = use_jinja;
        in.add_generation_prompt = true;
        in.enable_thinking       = false; // the next assistant turn opens with an empty think block
        in.chat_template_kwargs  = kwargs;
        in.chat_template_kwargs["enable_thinking"] = "false";
        in.tools = {{ tool, "", R"({"type":"object","properties":{"expression":{"type":"string"}}})" }};

        common_chat_msg user;
        user.role    = "user";
        user.content = "1+1";
        common_chat_msg asst;
        asst.role = "assistant";
        asst.tool_calls.push_back({ tool, R"({"expression":"1+1"})", "call_0" });
        common_chat_msg res;
        res.role         = "tool";
        res.content      = mark;
        res.tool_name    = tool;
        res.tool_call_id = "call_0";
        in.messages = { user, asst, res };

        const std::string text = common_chat_templates_apply(tmpls, in).prompt.str();
        const size_t m = text.rfind(mark);
        const size_t c = m == std::string::npos ? std::string::npos : text.rfind(close, m);
        if (c == std::string::npos) {
            err = "the template renders no </tool_call> before the tool result";
            return false;
        }
        pre  = text.substr(c + close.size(), m - c - close.size());
        post = text.substr(m + mark.size());
        if (pre.empty() || post.empty()) {
            err = "the template renders no text around the tool result";
            return false;
        }
        return true;
    } catch (const std::exception & e) {
        err = e.what();
        return false;
    }
}

bool server_chip::is_chip_tool(const std::string & name) const {
    return std::find(tools.begin(), tools.end(), name) != tools.end();
}

static void chip_set_timeouts(httplib::Client & cli, int64_t t_deadline_us) {
    const int64_t left_ms = std::max<int64_t>(1, (t_deadline_us - chip_now_us()) / 1000);
    // the service is on loopback: a connect that takes long means it is down
    cli.set_connection_timeout(std::chrono::milliseconds(std::min<int64_t>(left_ms, 1000)));
    cli.set_read_timeout(std::chrono::milliseconds(left_ms));
    cli.set_write_timeout(std::chrono::milliseconds(left_ms));
}

bool server_chip::check_version(int64_t t_deadline_us, std::string & err, bool & unreachable) {
    {
        std::lock_guard<std::mutex> lock(mtx_version);
        if (version_state == 1) {
            return true;
        }
        // a service with another version may be replaced, ask again after a while
        if (version_state == -1 && chip_now_us() - t_version_us < 30LL*1000*1000) {
            err = "service protocol version differs";
            return false;
        }
    }
    if (t_deadline_us <= chip_now_us()) {
        err = "timeout";
        return false;
    }
    try {
        httplib::Client cli(url);
        chip_set_timeouts(cli, t_deadline_us);
        if (!key.empty()) {
            cli.set_bearer_token_auth(key);
        }
        auto res = cli.Get("/v1/health");
        if (!res) {
            unreachable = res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout;
            err = "health: " + httplib::to_string(res.error());
            return false;
        }
        if (res->status != 200) {
            err = "health: HTTP " + std::to_string(res->status);
            return false;
        }
        const json j = json::parse(res->body);
        const int version = j.value("version", 0);
        std::lock_guard<std::mutex> lock(mtx_version);
        t_version_us = chip_now_us();
        if (version != CHIP_PROTOCOL_MAJOR) {
            version_state = -1;
            CHIP_WRN("service reports protocol version %d, engine speaks %d: chip calls get the error line\n", version, CHIP_PROTOCOL_MAJOR);
            err = "service protocol version differs";
            return false;
        }
        version_state = 1;
        CHIP_INF("service ok, version %d, chip_sha256 = %s, lock = %s\n", version,
                j.value("chip_sha256", std::string("?")).c_str(), j.value("lock", std::string("?")).c_str());
        return true;
    } catch (const std::exception & e) {
        err = std::string("health: ") + e.what();
        return false;
    }
}

void server_chip::forget_version() {
    std::lock_guard<std::mutex> lock(mtx_version);
    if (version_state == 1) {
        version_state = 0;
    }
}

std::string server_chip::status() {
    const int64_t t_now = chip_now_us();
    {
        std::lock_guard<std::mutex> lock(mtx_status);
        if (!status_text.empty() && t_now - t_status_us < 5LL*1000*1000) {
            return status_text;
        }
    }

    json s = {
        { "enabled",    enabled },
        { "url",        url     },
        { "tools",      tools   },
        { "timeout_ms", timeout_ms },
        { "engine_protocol", CHIP_PROTOCOL_MAJOR },
        { "request_policy_version", 1 },
        { "attest",     true    }, // every final response carries "chip": {attest, runs} (see README.md)
        { "min_text",   min_text },
        { "max_calls",  max_calls },
        { "echo",       echo_template ? "template" : "plain" },
    };
    bool healthy = false;
    try {
        httplib::Client cli(url);
        chip_set_timeouts(cli, t_now + 1000LL*1000);
        if (!key.empty()) {
            cli.set_bearer_token_auth(key);
        }
        auto res = cli.Get("/v1/health");
        if (!res) {
            s["error"] = httplib::to_string(res.error());
        } else if (res->status != 200) {
            s["error"] = "HTTP " + std::to_string(res->status);
        } else {
            const json h = json::parse(res->body);
            const int version = h.value("version", 0);
            healthy = h.value("ok", false) && version == CHIP_PROTOCOL_MAJOR;
            s["version"] = version;
            for (const char * k : { "chip_sha256", "lock", "executor", "sessions", "degraded" }) {
                if (h.contains(k)) {
                    s[k] = h.at(k);
                }
            }
            if (version != CHIP_PROTOCOL_MAJOR) {
                s["error"] = "service protocol version differs";
            }
        }
    } catch (const std::exception & e) {
        s["error"] = e.what();
    }
    s["healthy"] = healthy;

    std::lock_guard<std::mutex> lock(mtx_status);
    status_text = s.dump();
    t_status_us = t_now;
    return status_text;
}

bool server_chip::post(const std::string & path, const std::string & body, int64_t t_deadline_us, std::string & out, std::string & err, bool & unreachable) {
    if (!check_version(t_deadline_us, err, unreachable)) {
        return false;
    }
    if (t_deadline_us <= chip_now_us()) {
        err = "timeout";
        return false;
    }
    try {
        httplib::Client cli(url);
        chip_set_timeouts(cli, t_deadline_us);
        if (!key.empty()) {
            cli.set_bearer_token_auth(key);
        }
        auto res = cli.Post(path, body, "application/json");
        if (!res) {
            unreachable = res.error() == httplib::Error::Connection || res.error() == httplib::Error::ConnectionTimeout;
            err = path + ": " + httplib::to_string(res.error());
            if (unreachable) {
                forget_version();
            }
            return false;
        }
        if (res->status != 200) {
            err = path + ": HTTP " + std::to_string(res->status);
            forget_version();
            return false;
        }
        out = std::move(res->body);
        return true;
    } catch (const std::exception & e) {
        err = path + ": " + e.what();
        return false;
    }
}

server_chip_reply server_chip::sync(const std::string & session, const std::vector<llama_token> & tokens, int64_t t_deadline_us) {
    server_chip_reply r;
    const int64_t t0 = chip_now_us();

    json req = {
        { "session", session },
        { "tokens",  tokens  },
        { "final",   false   },
    };
    std::string out;
    if (post("/v1/sync", req.dump(), t_deadline_us, out, r.error, r.unreachable)) {
        try {
            const json j = json::parse(out);
            r.ok          = j.value("ok", false);
            r.pending_run = j.value("pending_run", false);
            if (!r.ok) {
                r.error = "/v1/sync: " + j.value("error", std::string("ok: false"));
            }
        } catch (const std::exception & e) {
            r.ok    = false;
            r.error = std::string("/v1/sync: bad reply: ") + e.what();
        }
    }
    r.ms = (chip_now_us() - t0) / 1000;
    return r;
}

server_chip_reply server_chip::run(const std::string & session, int64_t t_deadline_us) {
    server_chip_reply r;
    const int64_t t0 = chip_now_us();

    json req = {
        { "session",         session },
        { "max_chip_tokens", 150000  },
    };
    std::string out;
    if (post("/v1/run", req.dump(), t_deadline_us, out, r.error, r.unreachable)) {
        try {
            const json j = json::parse(out);
            r.ok   = j.value("ok", false);
            r.tool = j.value("tool", std::string());
            r.lock = j.value("lock", std::string());
            if (r.ok) {
                r.echo = j.at("echo").get<std::vector<llama_token>>();
            } else {
                r.error = "/v1/run: " + j.value("error", std::string("ok: false")) + ", lock = " + j.value("lock", std::string("?"));
            }
        } catch (const std::exception & e) {
            r.ok    = false;
            r.error = std::string("/v1/run: bad reply: ") + e.what();
        }
    }
    r.ms = (chip_now_us() - t0) / 1000;
    return r;
}

std::shared_ptr<server_chip_async> server_chip::sync_async(const std::string & session, std::vector<llama_token> tokens) {
    auto st = std::make_shared<server_chip_async>();
    const int64_t t_deadline_us = chip_now_us() + 1000LL*timeout_ms;
    std::thread([this, st, session, tokens = std::move(tokens), t_deadline_us]() {
        auto r = sync(session, tokens, t_deadline_us);
        {
            std::lock_guard<std::mutex> lock(st->mtx);
            st->reply = std::move(r);
            st->done  = true;
        }
        st->cv.notify_all();
    }).detach();
    return st;
}

void server_chip::end_async(const std::string & session, std::vector<llama_token> tokens) {
    const int64_t t_deadline_us = chip_now_us() + 1000LL*timeout_ms;
    std::thread([this, session, tokens = std::move(tokens), t_deadline_us]() {
        json req = {
            { "session", session },
            { "tokens",  tokens  },
        };
        std::string out, err;
        bool unreachable = false;
        if (!post("/v1/end", req.dump(), t_deadline_us, out, err, unreachable)) {
            LOG_DBG("chip: /v1/end failed: %s\n", err.c_str());
        }
    }).detach();
}
