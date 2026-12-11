#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash (DFlash2 only) sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// false if no implementation reads common_speculative_draft_params::prompt, the caller can then leave it empty
bool common_speculative_need_prompt(const common_speculative * spec);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// host-side timing of the speculative path, off unless the environment variable LLAMA_SPEC_TIMING is set to a non-zero value
// common_speculative_print_stats() prints the totals since its last call
enum common_speculative_timing_site {
    COMMON_SPECULATIVE_TIMING_SEQ_RM_DRAFT,   // removal of the drafted tokens from the draft context
    COMMON_SPECULATIVE_TIMING_SEQ_RM_RESTORE, // removal after a checkpoint restore
    COMMON_SPECULATIVE_TIMING_SEQ_RM_ACCEPT,  // removal after a verify step
    COMMON_SPECULATIVE_TIMING_SEQ_RM_SKIP,    // verify steps that needed no removal, count only
    COMMON_SPECULATIVE_TIMING_SEQ_RM_SKIP_REFUSED, // every draft token accepted, but the memory did not confirm the skip, count only
    COMMON_SPECULATIVE_TIMING_PROMPT_COPY,         // draft steps that copied the prompt for the drafters, count only
    COMMON_SPECULATIVE_TIMING_PROMPT_COPY_SKIPPED, // draft steps with no drafter that reads the prompt, count only
    COMMON_SPECULATIVE_TIMING_VERIFY_GREEDY,       // verify steps by acceptance path, count only
    COMMON_SPECULATIVE_TIMING_VERIFY_REJECTION,
    COMMON_SPECULATIVE_TIMING_VERIFY_REPLAY,
    COMMON_SPECULATIVE_TIMING_VERIFY_SYNTH,
    COMMON_SPECULATIVE_TIMING_CHIP_NO_DRAFT,       // steps that could draft but the chip held the draft back, count only
    COMMON_SPECULATIVE_TIMING_CHIP_DRAFT_CUT,      // drafts cut before </tool_call>, count only
    COMMON_SPECULATIVE_TIMING_PROCESS,        // common_speculative_process(), generation steps
    COMMON_SPECULATIVE_TIMING_PROCESS_PROMPT, // common_speculative_process(), prompt batches
    COMMON_SPECULATIVE_TIMING_COUNT,
};

// adds its own lifetime to the site, does nothing when the timing is off
struct common_speculative_timer {
    common_speculative_timer(common_speculative * spec, enum common_speculative_timing_site site);
    ~common_speculative_timer();

    common_speculative * spec;
    const enum common_speculative_timing_site site;
    const int64_t t_start_us; // negative when off
};

// counts one event of the site, with no duration
void common_speculative_timing_count(common_speculative * spec, enum common_speculative_timing_site site);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
