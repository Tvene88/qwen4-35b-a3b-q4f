// chip sidecar: calls to inline tools stay in the content (or the reasoning), other tools are parsed as before
//   test-chip-parse [template.jinja]   (default: the Qwen3.5 template from models/templates)

#include "chat.h"
#include "chat-auto-parser.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    n_fail += !ok;
}

static common_chat_tool tool(const std::string & name, const std::string & arg) {
    return { name, "test tool " + name,
        "{\"type\":\"object\",\"properties\":{\"" + arg + "\":{\"type\":\"string\"}},\"required\":[\"" + arg + "\"]}" };
}

static common_chat_msg parse(const common_chat_templates * tmpls, bool chip, bool web, bool think, const std::string & gen) {
    common_chat_templates_inputs in;
    common_chat_msg user;
    user.role    = "user";
    user.content = "hi";
    in.messages  = { user };
    in.tools     = { tool("calc", "expression"), tool("recall", "words") };
    if (web) {
        in.tools.push_back(tool("web_search", "query"));
    }
    in.enable_thinking  = think;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    if (chip) {
        in.inline_tools = { "calc", "logic", "recall", "hop", "get", "self", "remember", "forget" };
    }
    auto params = common_chat_templates_apply(tmpls, in);

    common_chat_parser_params pp;
    pp.format            = params.format;
    pp.generation_prompt = common_chat_input(params.generation_prompt);
    pp.parser            = params.parser;
    return common_chat_parse(common_chat_input(gen), false, pp);
}

int main(int argc, char ** argv) {
    std::string path = argc > 1 ? argv[1] : "models/templates/Qwen3.5-4B.jinja";
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "cannot read %s\n", path.c_str());
        return 2;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    auto tmpls = common_chat_templates_init(nullptr, ss.str(), "", "<|im_end|>");

    const std::string calc = "<tool_call>\n<function=calc>\n<parameter=expression>\n84/18\n</parameter>\n</function>\n</tool_call>";
    const std::string web  = "<tool_call>\n<function=web_search>\n<parameter=query>\nparis\n</parameter>\n</function>\n</tool_call>";
    const std::string echo = "\n= 4.66666666667\n";

    {
        auto m = parse(tmpls.get(), true, true, false, calc + echo + "done");
        check(m.tool_calls.empty() && m.content == calc + echo + "done", "chip on: calc call + echo stay content");
    }
    {
        auto m = parse(tmpls.get(), true, true, false, calc + echo + "now searching\n" + web);
        check(m.tool_calls.size() == 1 && m.tool_calls[0].name == "web_search" && m.content.find("= 4.66666666667") != std::string::npos,
              "chip on: calc in content, then web_search as tool call");
    }
    {
        auto m = parse(tmpls.get(), false, true, false, calc);
        check(m.tool_calls.size() == 1 && m.tool_calls[0].name == "calc", "chip off: calc is a tool call");
    }
    {
        auto m = parse(tmpls.get(), true, true, true, "let me compute " + calc + echo + "so 4.67\n</think>\n\nThe answer is 4.67.");
        printf("      reasoning = [%s]\n      content   = [%s]\n", m.reasoning_content.c_str(), m.content.c_str());
        check(m.reasoning_content.find("= 4.66666666667") != std::string::npos && m.content == "The answer is 4.67.",
              "chip on: calc inside the reasoning stays reasoning");
    }
    {
        auto m = parse(tmpls.get(), true, false, true, "let me compute " + calc + echo + "so 4.67\n</think>\n\nThe answer is 4.67.");
        printf("      reasoning = [%s]\n      content   = [%s]\n", m.reasoning_content.c_str(), m.content.c_str());
        check(m.reasoning_content.find("= 4.66666666667") != std::string::npos && m.content == "The answer is 4.67.",
              "chip on, only chip tools: calc inside the reasoning stays reasoning");
    }
    printf("%d failed\n", n_fail);
    return n_fail ? 1 : 0;
}
