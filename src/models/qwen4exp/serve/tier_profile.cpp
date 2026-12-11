// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt_version.h"
#include "basalt_git.h"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_engine.hpp"
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <functional>

namespace basalt::models::qwen4exp::serve {

// write the learned profile (between requests and at QUIT: a prompt's lent slots are back by then).  A swap
// still in flight counts as done - its expert is resident once the copy lands.  `why`: for the log.
namespace {
std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    return out;
}

void write_u64_matrix(std::ostream& os, const std::vector<uint64_t>& v, int64_t n_layers, int64_t n_experts) {
    os << "[";
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l > 0) os << ",";
        os << "\n      [";
        const size_t base = (size_t) l * (size_t) n_experts;
        for (int64_t e = 0; e < n_experts; ++e) {
            if (e > 0) os << ",";
            os << v[base + (size_t) e];
        }
        os << "]";
    }
    os << "\n    ]";
}

void write_f64_matrix(std::ostream& os, const std::vector<double>& v, int64_t n_layers, int64_t n_experts) {
    os << "[";
    char buf[48];
    for (int64_t l = 0; l < n_layers; ++l) {
        if (l > 0) os << ",";
        os << "\n      [";
        const size_t base = (size_t) l * (size_t) n_experts;
        for (int64_t e = 0; e < n_experts; ++e) {
            if (e > 0) os << ",";
            std::snprintf(buf, sizeof buf, "%.12g", v[base + (size_t) e]);
            os << buf;
        }
        os << "]";
    }
    os << "\n    ]";
}
}  // namespace

void QfnEngine::save_expert_stats(const char* why) {
    if (o.expert_stats_save.empty()) return;
    const size_t total = (size_t) g.n_layers * (size_t) g.n_expert;
    std::vector<uint64_t> pre_cnt(total, 0ULL), dec_cnt(total, 0ULL);
    std::vector<double> pre_wsum(total, 0.0), dec_wsum(total, 0.0);
    int64_t pre_rows = 0, dec_rows = 0;

    if (!sp.expert_stats_read(pre_cnt, pre_wsum, pre_rows)) {
        basalt::log::warn("basalt serve", "expert telemetry: failed to read prefill counters (%s)", why);
        return;
    }
    {
        std::vector<uint64_t> vp_cnt(total, 0ULL), vd_cnt(total, 0ULL);
        std::vector<double> vp_wsum(total, 0.0), vd_wsum(total, 0.0);
        int64_t vp_rows = 0, vd_rows = 0;
        if (!ver.read_expert_stats(vp_cnt, vp_wsum, vp_rows, vd_cnt, vd_wsum, vd_rows)) {
            basalt::log::warn("basalt serve", "expert telemetry: failed to read verifier counters (%s)", why);
            return;
        }
        for (size_t i = 0; i < total; ++i) {
            pre_cnt[i] += vp_cnt[i];
            pre_wsum[i] += vp_wsum[i];
            dec_cnt[i] += vd_cnt[i];
            dec_wsum[i] += vd_wsum[i];
        }
        pre_rows += vp_rows;
        dec_rows += vd_rows;
    }

    const std::filesystem::path out_path(o.expert_stats_save);
    std::error_code ec;
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        basalt::log::warn("basalt serve", "expert telemetry: could not open %s for writing", tmp_path.c_str());
        return;
    }

    const std::string model_name = std::filesystem::path(o.model).filename().string();
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"model\": \"" << json_escape(model_name) << "\",\n"
        << "  \"model_path\": \"" << json_escape(o.model) << "\",\n"
        << "  \"basalt_version\": \"" << json_escape(BASALT_VERSION) << "\",\n"
        << "  \"basalt_revision\": \"" << BASALT_BENCH_GIT << (BASALT_BENCH_DIRTY ? "-dirty" : "") << "\",\n"
        << "  \"completed_requests\": " << stats_completed_requests << ",\n"
        << "  \"snapshot_type\": \"cumulative\",\n"
        << "  \"reason\": \"" << json_escape(why) << "\",\n"
        << "  \"n_layers\": " << g.n_layers << ",\n"
        << "  \"n_experts\": " << g.n_expert << ",\n"
        << "  \"n_experts_used\": " << g.n_expert_used << ",\n"
        << "  \"config\": {\n"
        << "    \"adapt_every\": " << o.adapt_every << ",\n"
        << "    \"adapt_swaps\": " << o.adapt_swaps << ",\n"
        << "    \"spec\": " << o.spec << ",\n"
        << "    \"suffix_draft\": " << o.suffix_draft << ",\n"
        << "    \"prompt_cache\": " << o.prompt_cache << ",\n"
        << "    \"short_read\": " << o.short_read << ",\n"
        << "    \"route_tail_skip\": " << o.route.tail_skip << ",\n"
        << "    \"route_prior\": " << o.route.prior << ",\n"
        << "    \"max_context\": " << o.max_context << "\n"
        << "  },\n"
        << "  \"prefill\": {\n"
        << "    \"processed_rows\": " << pre_rows << ",\n"
        << "    \"activation_counts\": ";
    write_u64_matrix(ofs, pre_cnt, g.n_layers, g.n_expert);
    ofs << ",\n    \"routing_weight_sums\": ";
    write_f64_matrix(ofs, pre_wsum, g.n_layers, g.n_expert);
    ofs << "\n  },\n"
        << "  \"decode\": {\n"
        << "    \"processed_rows\": " << dec_rows << ",\n"
        << "    \"activation_counts\": ";
    write_u64_matrix(ofs, dec_cnt, g.n_layers, g.n_expert);
    ofs << ",\n    \"routing_weight_sums\": ";
    write_f64_matrix(ofs, dec_wsum, g.n_layers, g.n_expert);
    ofs << "\n  }\n"
        << "}\n";
    ofs.flush();
    if (!ofs.good()) {
        basalt::log::warn("basalt serve", "expert telemetry: write failed for %s", tmp_path.c_str());
        return;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        basalt::log::warn("basalt serve", "expert telemetry: rename failed for %s: %s",
                          o.expert_stats_save.c_str(), ec.message().c_str());
        return;
    }
    basalt::log::info("basalt serve",
                      "expert telemetry saved to %s (%s; prefill_rows=%lld, decode_rows=%lld)",
                      o.expert_stats_save.c_str(), why, (long long) pre_rows, (long long) dec_rows);
}


void QfnEngine::save_razor_stats(const char* why) {
    if (o.razor_stats_save.empty()) return;
    const size_t total = (size_t) g.n_layers * (size_t) g.n_expert;
    std::vector<uint64_t> cnt(total, 0ULL);
    std::vector<double> wsum(total, 0.0), sqsum(total, 0.0);
    int64_t rows = 0;
    if (!sp.razor_stats_read(cnt, wsum, sqsum, rows)) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: failed to read prefill counters (%s)", why);
        return;
    }
    std::vector<double> scores(total, 0.0);
    for (size_t i = 0; i < total; ++i) {
        const double denom = cnt[i] > 0ULL ? (double) cnt[i] : 1.0;
        scores[i] = std::sqrt(std::max(0.0, sqsum[i] / denom));
    }

    const std::filesystem::path out_path(o.razor_stats_save);
    std::error_code ec;
    if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path(), ec);
    const std::filesystem::path tmp_path = out_path.string() + ".tmp";
    std::ofstream ofs(tmp_path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: could not open %s for writing", tmp_path.c_str());
        return;
    }

    const std::string model_name = std::filesystem::path(o.model).filename().string();
    ofs << "{\n"
        << "  \"schema_version\": 1,\n"
        << "  \"criterion\": \"refill\",\n"
        << "  \"aggregation\": \"conditional_rms\",\n"
        << "  \"scope\": \"prefill_only\",\n"
        << "  \"model\": \"" << json_escape(model_name) << "\",\n"
        << "  \"model_path\": \"" << json_escape(o.model) << "\",\n"
        << "  \"basalt_version\": \"" << json_escape(BASALT_VERSION) << "\",\n"
        << "  \"basalt_revision\": \"" << BASALT_BENCH_GIT << (BASALT_BENCH_DIRTY ? "-dirty" : "") << "\",\n"
        << "  \"completed_requests\": " << stats_completed_requests << ",\n"
        << "  \"reason\": \"" << json_escape(why) << "\",\n"
        << "  \"n_layers\": " << g.n_layers << ",\n"
        << "  \"n_experts\": " << g.n_expert << ",\n"
        << "  \"n_experts_used\": " << g.n_expert_used << ",\n"
        << "  \"prefill_tokens\": " << rows << ",\n"
        << "  \"activation_counts\": ";
    write_u64_matrix(ofs, cnt, g.n_layers, g.n_expert);
    ofs << ",\n  \"routing_weight_sums\": ";
    write_f64_matrix(ofs, wsum, g.n_layers, g.n_expert);
    ofs << ",\n  \"razor_damage_sq_sums\": ";
    write_f64_matrix(ofs, sqsum, g.n_layers, g.n_expert);
    ofs << ",\n  \"razor_scores\": ";
    write_f64_matrix(ofs, scores, g.n_layers, g.n_expert);
    ofs << "\n}\n";
    ofs.flush();
    if (!ofs.good()) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: write failed for %s", tmp_path.c_str());
        return;
    }
    ofs.close();
    std::filesystem::rename(tmp_path, out_path, ec);
    if (ec) {
        basalt::log::warn("basalt serve", "RAZOR telemetry: rename failed for %s: %s",
                          o.razor_stats_save.c_str(), ec.message().c_str());
        return;
    }
    basalt::log::info("basalt serve",
                      "RAZOR refill telemetry saved to %s (%s; prefill_tokens=%lld)",
                      o.razor_stats_save.c_str(), why, (long long) rows);
}

// write the learned profile (between requests and at QUIT: a prompt's lent slots are back by then).  A swap
// still in flight counts as done - its expert is resident once the copy lands.  `why`: for the log.
void QfnEngine::save_profile(const char* why) {
    if (heat.empty()) return;
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

// PROBE adapt [every=N] [swaps=N] [decay=F] [profile=FILE], between requests (basalt-probe): the expert tiers
// go back to their placement at READY, or with FILE to its ranking placed rank for rank into the same slots;
// the routing counts, the round counter and the draft policy start again; the session's cached prompts are
// dropped; the adaptive tier's settings apply to the requests that follow.  Only slots whose expert differs
// are copied, in rounds of as many as the RAM copy has free places for.

bool QfnEngine::probe_adapt(const std::string& cmd, std::string& e) {
    const auto t0 = Clock::now();
    if (drive.d.usage.empty() || !adapt_fast || host_res.empty()) {
        e = "PROBE adapt: needs the adaptive tier on the main card (--adapt-every and --adapt-swaps above 0, "
            "no layer split)";
        return false;
    }
    if (!xpeers.empty() || (peer.valid() && peer.exclusive())) {
        e = "PROBE adapt: not with more than one peer card or an exclusive peer tier";
        return false;
    }
    int every = o.adapt_every, swaps_n = o.adapt_swaps;
    float decay = fast_decay;
    std::string pfile;
    std::istringstream kvs(cmd.substr(11));
    for (std::string kv; kvs >> kv;) {
        const size_t eq = kv.find('=');
        const std::string key = eq == std::string::npos ? kv : kv.substr(0, eq);
        const std::string val = eq == std::string::npos ? std::string() : kv.substr(eq + 1);
        if (key == "every" && !val.empty()) every = std::atoi(val.c_str());
        else if (key == "swaps" && !val.empty()) swaps_n = std::atoi(val.c_str());
        else if (key == "decay" && !val.empty()) decay = (float) std::atof(val.c_str());
        else if (key == "profile" && !val.empty()) pfile = val;
        else { e = "PROBE adapt: bad setting " + kv; return false; }
    }
    if (every < 1 || swaps_n < 1 || !(decay > 0.0f && decay < 1.0f)) {
        e = "PROBE adapt: every and swaps must be at least 1, decay between 0 and 1";
        return false;
    }
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) { e = "PROBE adapt: a prompt's loan is still out"; return false; }
    // the target: (slot, residency index) per tier
    std::vector<std::pair<int32_t, int32_t>> want_main, want_peer;
    std::vector<int32_t> rank_new = prof_rank_start;
    if (pfile.empty()) {
        for (size_t i = 0; i < res_at_start.size(); ++i)
            if (res_at_start[i] >= 0) want_main.emplace_back(res_at_start[i], (int32_t) i);
        for (size_t i = 0; i < peer_at_start.size(); ++i)
            if (peer_at_start[i] >= 0) want_peer.emplace_back(peer_at_start[i], (int32_t) i);
    } else {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        for (int64_t l = 1; l < g.n_layers; ++l)
            if (lay.blob_bytes(l) != lay.blob_bytes(0)) { e = "PROBE adapt: profile= needs one blob size"; return false; }
        if (xcache.per_layer_admission()) { e = "PROBE adapt: profile= needs a cache shared by all layers"; return false; }
        std::vector<std::pair<int32_t, int32_t>> q;
        int64_t qslots = 0;
        if (!basalt::core::read_expert_profile(basalt::core::FileRange(pfile), g.n_layers, g.n_expert, q, qslots, e)) {
            e = "PROBE adapt: " + e;
            return false;
        }
        if (peer_hot_share > 0) {
            size_t at = 0, fill = 0;
            (void) peer_hot_share_order(q, peer_hot_share, at, fill);
        }
        // the start's slots in its ranking's order take the file's ranks in order
        std::vector<int32_t> main_slots, peer_slots;
        for (const auto& pr : profile) {
            const size_t i = (size_t) pr.first * g.n_expert + pr.second;
            if (i >= res_at_start.size()) continue;
            if (res_at_start[i] >= 0) main_slots.push_back(res_at_start[i]);
            else if (i < peer_at_start.size() && peer_at_start[i] >= 0) peer_slots.push_back(peer_at_start[i]);
        }
        std::vector<uint8_t> taken(res_at_start.size(), 0);
        size_t k = 0;
        for (const auto& pr : q) {
            const size_t i = (size_t) pr.first * g.n_expert + pr.second;
            if (k >= main_slots.size()) break;
            if (i >= taken.size() || taken[i]) continue;
            taken[i] = 1;
            want_main.emplace_back(main_slots[k++], (int32_t) i);
        }
        k = 0;
        for (const auto& pr : q) {
            const size_t i = (size_t) pr.first * g.n_expert + pr.second;
            if (k >= peer_slots.size()) break;
            if (i >= taken.size() || taken[i]) continue;
            taken[i] = 1;
            want_peer.emplace_back(peer_slots[k++], (int32_t) i);
        }
        rank_new.assign(rank_new.size(), (int32_t) q.size());
        for (size_t r = 0; r < q.size(); ++r) {
            const size_t i = (size_t) q[r].first * g.n_expert + q[r].second;
            if (i < rank_new.size() && rank_new[i] == (int32_t) q.size()) rank_new[i] = (int32_t) r;
        }
    }
    if (!ver.wait_commit(e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "PROBE adapt: an adaptive swap failed"; return false; }
    if (peer.valid()) peer.apply_pending(true);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("PROBE adapt: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // the main card: an expert leaving a slot without a RAM place takes a free one first (as a round's swap)
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const int64_t live_slots = xcache.slots();
    std::vector<int32_t> holder((size_t) live_slots, -1);   // slot -> residency index
    for (size_t i = 0; i < host_res.size(); ++i)
        if (host_res[i] >= 0 && host_res[i] < live_slots) holder[(size_t) host_res[i]] = (int32_t) i;
    // the target is the set of experts: one already in a slot stays there, each missing one takes the slot of
    // an expert outside the set (its own target slot first)
    std::vector<std::pair<int32_t, int32_t>> todo, later;
    // a missing expert takes only a free slot its blob fits: with sized slots (layers of different blob sizes) a
    // smaller layer's slot would be overrun
    const auto fits_in = [&](const basalt::core::ExpertCache& c) {
        return [&c, &lay, n_expert = g.n_expert](size_t sl, int32_t i) {
            const uint64_t* off = c.slot_offsets();
            if (off == nullptr) return true;
            const uint64_t end = sl + 1 < (size_t) c.full_slots() ? off[sl + 1] : (uint64_t) c.full_bytes();
            return lay.blob_bytes(i / n_expert) <= end - off[sl];
        };
    };
    const auto pair_up = [](const std::vector<std::pair<int32_t, int32_t>>& want, const std::vector<int32_t>& res,
                            const std::vector<int32_t>& holder, std::vector<std::pair<int32_t, int32_t>>& out,
                            const std::function<bool(size_t, int32_t)>& fits) {
        std::vector<uint8_t> in_set(res.size(), 0);
        for (const auto& w : want)
            if (w.first >= 0 && w.first < (int32_t) holder.size()) in_set[(size_t) w.second] = 1;
        std::vector<uint8_t> free_slot(holder.size(), 0);
        for (size_t sl = 0; sl < holder.size(); ++sl) free_slot[sl] = holder[sl] < 0 || !in_set[(size_t) holder[sl]];
        std::vector<int32_t> missing;
        for (const auto& w : want) {
            if (!in_set[(size_t) w.second] || res[(size_t) w.second] >= 0) continue;
            if (free_slot[(size_t) w.first]) { out.push_back(w); free_slot[(size_t) w.first] = 0; }
            else missing.push_back(w.second);
        }
        for (int32_t i : missing) {
            size_t sl = 0;   // restart the scan for every expert
            size_t first_free = free_slot.size();   // first free slot, whatever fits
            while (sl < free_slot.size()) {
                if (free_slot[sl]) {
                    if (first_free == free_slot.size()) first_free = sl;
                    if (fits(sl, i)) break;
                }
                ++sl;
            }
            if (sl == free_slot.size()) {
                // nothing passed the size check: take the first free slot
                if (first_free < free_slot.size()) sl = first_free;
                else continue;
            }
            out.emplace_back((int32_t) sl, i);
            free_slot[sl] = 0;
        }
    };
    pair_up(want_main, host_res, holder, todo, fits_in(xcache));
    struct Mv { int32_t slot, in, out; uint64_t off; bool xchg; };
    std::vector<Mv> mv;
    int64_t moved = 0, kept = 0;
    for (int pass = 0; pass < 2 && !todo.empty(); ++pass) {   // an expert still resident somewhere waits a pass
        later.clear();
        size_t at = 0;
        while (at < todo.size()) {
            mv.clear();
            auto return_spares = [&](size_t from) {
                for (size_t idx = from; idx < mv.size(); ++idx)
                    if (mv[idx].xchg) src.spare_return(mv[idx].out / g.n_expert, mv[idx].off);
            };
            for (; at < todo.size(); ++at) {
                const auto [slot, in] = todo[at];
                if (host_res[(size_t) in] >= 0) { later.push_back(todo[at]); continue; }
                const int32_t out = holder[(size_t) slot];
                const int64_t li = in / g.n_expert, ei = in % g.n_expert;
                const bool xchg = out >= 0 && src.complement_ready() && src.has_resident(li, ei) &&
                                  !src.has_resident(out / g.n_expert, out % g.n_expert);
                uint64_t off = 0;
                if (xchg) {
                    uint8_t* dst = src.spare_take(out / g.n_expert, off);
                    if (dst == nullptr) {
                        if (mv.empty()) { e = "PROBE adapt: no free RAM place for an evicted expert"; return false; }
                        break;
                    }
                    if (cudaMemcpyAsync(dst, xcache.device_slot(slot), (size_t) lay.blob_bytes(out / g.n_expert),
                                        cudaMemcpyDeviceToHost, adapt_stream) != cudaSuccess) {
                        e = std::string("PROBE adapt: an eviction copy failed: ") + cudaGetErrorString(cudaGetLastError());
                        (void) cudaStreamSynchronize(adapt_stream);
                        src.spare_return(out / g.n_expert, off);
                        return_spares(0);
                        return false;
                    }
                }
                mv.push_back({slot, in, out, off, xchg});
            }
            if (mv.empty()) break;
            if (cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
                e = std::string("PROBE adapt: ") + cudaGetErrorString(cudaGetLastError());
                return_spares(0);
                return false;
            }
            for (size_t mi = 0; mi < mv.size(); ++mi) {
                const Mv& m = mv[mi];
                if (m.out < 0) continue;
                const int64_t lo = m.out / g.n_expert, eo = m.out % g.n_expert;
                if (m.xchg && !src.spare_land(lo, eo, m.off)) {
                    return_spares(mi);
                    e = "PROBE adapt: an evicted expert has no RAM place";
                    return false;
                }
                host_res[(size_t) m.out] = basalt::core::kNotResident;
                holder[(size_t) m.slot] = -1;
                srcp->prefetch(lo, eo);
            }
            for (const Mv& m : mv) {
                const int64_t li = m.in / g.n_expert;
                const uint8_t* b = srcp->blob(li, m.in % g.n_expert);
                if (b == nullptr || cudaMemcpyAsync(xcache.device_slot(m.slot), b, (size_t) lay.blob_bytes(li),
                                                    cudaMemcpyHostToDevice, adapt_stream) != cudaSuccess) {
                    (void) cudaStreamSynchronize(adapt_stream);
                    res_upload();
                    e = "PROBE adapt: an expert's copy into its slot failed";
                    return false;
                }
            }
            if (cudaStreamSynchronize(adapt_stream) != cudaSuccess) {
                res_upload();
                e = std::string("PROBE adapt: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            for (const Mv& m : mv) {
                const int64_t li = m.in / g.n_expert, ei = m.in % g.n_expert;
                host_res[(size_t) m.in] = m.slot;
                holder[(size_t) m.slot] = m.in;
                if (m.xchg) src.spare_release(li, ei);
                srcp->release(li, ei);
                ++moved;
            }
        }
        todo.swap(later);
    }
    kept += (int64_t) todo.size();
    res_upload();
    relend();
    int64_t peer_moved = 0;
    if (peer.valid()) {
        peer.apply_pending(true);
        const std::vector<int32_t>& pres = peer.residency();
        std::vector<int32_t> pholder((size_t) peer.cache().slots(), -1);
        for (size_t i = 0; i < pres.size(); ++i)
            if (pres[i] >= 0 && pres[i] < (int32_t) pholder.size()) pholder[(size_t) pres[i]] = (int32_t) i;
        std::vector<std::pair<int32_t, int32_t>> pwant, pw;
        for (const auto& sw : want_peer)
            if (host_res[(size_t) sw.second] < 0) pwant.push_back(sw);
            else ++kept;   // the main card holds it
        pair_up(pwant, pres, pholder, pw, fits_in(peer.cache()));
        if (!peer.place(pw, peer_moved, e)) { e = "PROBE adapt: " + e; return false; }
    }
    // the adaptation and the draft policy start again, as after a load
    std::fill(drive.d.usage.begin(), drive.d.usage.end(), 0.0f);
    std::fill(heat.begin(), heat.end(), 0.0);
    rounds = 0;
    ba_win = 0;
    xq_saturated = false;
    prof_rank = rank_new;
    // (the shared engine's conversations stay as they are: their cells and running state do not depend on where the experts
    // sit; only the policy and routing counts above start again, and the cells every session backed past READY stay backed)
    o.adapt_every = every;
    o.adapt_swaps = swaps_n;
    o.adapt_decay = decay;
    o.adapt_decay_set = true;
    fast_decay = decay;
    std::printf("PROBE end adapt every=%d swaps=%d decay=%.3f moved=%lld peer_moved=%lld kept=%lld ms=%.0f\n",
                every, swaps_n, (double) decay, (long long) moved, (long long) peer_moved, (long long) kept,
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return true;
}


// PROBE set share=F: the CPU pool's share of a prompt's streamed experts; PROBE adapt: above
basalt::model::Result QfnEngine::probe_command(const std::string& line) {
    std::string e;
    if (line.rfind("PROBE set ", 0) == 0) {
        std::istringstream kvs(line.substr(10));
        for (std::string kv; kvs >> kv;) {
            const size_t eq = kv.find('=');
            const std::string key = eq == std::string::npos ? kv : kv.substr(0, eq);
            const double v = eq == std::string::npos ? -1.0 : std::atof(kv.c_str() + eq + 1);
            if (key == "share" && v >= 0 && v <= 1) sp.set_cpu_share(v);
            else return {basalt::model::Status::Error, "PROBE: bad setting " + kv};
        }
        return {};
    }
    if (line == "PROBE adapt" || line.rfind("PROBE adapt ", 0) == 0) {
        ba_join();
        if (!finish_loan_return(true, e) || !probe_adapt(line, e)) return {basalt::model::Status::Error, e};
        return {};
    }
    return {basalt::model::Status::NotImplemented, "PROBE: expected PROBE rates, PROBE set or PROBE adapt"};
}

}  // namespace basalt::models::qwen4exp::serve
