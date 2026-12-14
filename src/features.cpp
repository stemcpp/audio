#include "stem/audio.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::audio {

void hamming_periodic(MutArrayRef<f64> out) noexcept {
    const usize n = out.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = 1.0;
        return;
    }
    const f64 nf = as<f64>(n);
    for (usize i = 0; i < n; ++i) {
        out[i] = 0.54 - 0.46 * keel::cos(kTau * as<f64>(i) / nf);
    }
}

Error mel_filterbank(f64 sample_rate, usize num_bands, usize fft_len, MutMatRef<f64> fb,
                     MutArrayRef<f64> center_freqs_hz) noexcept {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || fft_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    if (num_bands == 0) {
        return Error::ok();
    }
    if (num_bands >= Limits<usize>::kMax - 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = fft_len / 2 + 1;
    if (fb.rows() != num_bands || fb.cols() != h || center_freqs_hz.size() < num_bands) {
        return ErrorCode::InvalidArgument;
    }

    f64* fb_ptr = fb.data();
    const usize total = num_bands * h;
    for (usize i = 0; i < total; ++i) {
        fb_ptr[i] = 0.0;
    }

    const f64 mel_max = hz_to_mel(sample_rate * 0.5);
    const f64 denom_bands = as<f64>(num_bands + 1);
    const f64 fft_f = as<f64>(fft_len);

    for (usize b = 0; b < num_bands; ++b) {
        const f64 m_lo = as<f64>(b) / denom_bands * mel_max;
        const f64 m_ce = as<f64>(b + 1) / denom_bands * mel_max;
        const f64 m_hi = as<f64>(b + 2) / denom_bands * mel_max;
        const f64 f_lo = mel_to_hz(m_lo);
        const f64 f_ce = mel_to_hz(m_ce);
        const f64 f_hi = mel_to_hz(m_hi);
        center_freqs_hz[b] = f_ce;

        for (usize k = 0; k < h; ++k) {
            const f64 f = as<f64>(k) * sample_rate / fft_f;
            f64 val = 0.0;
            if (f >= f_lo && f <= f_ce && f_ce > f_lo) {
                val = (f - f_lo) / (f_ce - f_lo);
            } else if (f > f_ce && f <= f_hi && f_hi > f_ce) {
                val = (f_hi - f) / (f_hi - f_ce);
            }
            fb_ptr[b + k * num_bands] = val;
        }
        const f64 bw = f_hi - f_lo;
        if (bw > 0.0) {
            const f64 inv = 2.0 / bw;
            for (usize k = 0; k < h; ++k) {
                fb_ptr[b + k * num_bands] *= inv;
            }
        }
    }
    return Error::ok();
}

Error audio_delta(ArrayRef<f64> x, usize window_length, MutArrayRef<f64> y, Allocator* alloc) {
    return audio_delta(x, window_length, ArrayRef<f64>{}, y, MutArrayRef<f64>{}, alloc);
}

Error audio_delta(ArrayRef<f64> x, usize window_length, ArrayRef<f64> zi, MutArrayRef<f64> y,
                  MutArrayRef<f64> zf, Allocator* alloc) {
    if (window_length < 3 || (window_length & 1u) == 0u ||
        window_length > as<usize>(Limits<i64>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    const usize state_len = window_length - 1;
    if (!zi.empty() && zi.size() < state_len) {
        return ErrorCode::InvalidArgument;
    }
    if (!zf.empty() && zf.size() < state_len) {
        return ErrorCode::InvalidArgument;
    }

    const usize half = window_length / 2;
    f64 denom = 0.0;
    for (usize i = 1; i <= half; ++i) {
        const f64 fi = as<f64>(i);
        denom += fi * fi;
    }
    if (!(denom > 0.0)) {
        denom = 1.0;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> b(window_length, scratch.allocator());
    const f64 half_f = as<f64>(half);
    for (usize k = 0; k < window_length; ++k) {
        b[k] = (half_f - as<f64>(k)) / denom;
    }
    Array<f64> z(state_len, 0.0, scratch.allocator());
    if (!zi.empty()) {
        for (usize i = 0; i < state_len; ++i) {
            z[i] = zi[i];
        }
    }

    // Copy input if y partially overlaps x at a higher address (`x < y < x + n`),
    // where forward writes to y[i] would clobber unread x[j > i].
    const f64* x_src = x.data();
    Array<f64> x_copy(0, scratch.allocator());
    if (n > 0 && x.data() != nullptr && y.data() != nullptr) {
        const usize x_addr = reinterpret_cast<usize>(x.data());
        const usize y_addr = reinterpret_cast<usize>(y.data());
        if (y_addr > x_addr && (y_addr - x_addr) < n * sizeof(f64)) {
            x_copy.resize(n);
            for (usize i = 0; i < n; ++i) {
                x_copy[i] = x[i];
            }
            x_src = x_copy.data();
        }
    }

    for (usize i = 0; i < n; ++i) {
        const f64 xv = x_src[i];
        y[i] = b[0] * xv + z[0];
        for (usize k = 0; k + 1 < state_len; ++k) {
            z[k] = b[k + 1] * xv + z[k + 1];
        }
        z[state_len - 1] = b[window_length - 1] * xv;
    }

    if (!zf.empty()) {
        for (usize i = 0; i < state_len; ++i) {
            zf[i] = z[i];
        }
    }
    return Error::ok();
}

void hamming_periodic(MutArrayRef<f32> out) noexcept {
    const usize n = out.size();
    if (n == 0) {
        return;
    }
    if (n == 1) {
        out[0] = 1.0f;
        return;
    }
    const f64 nf = as<f64>(n);
    for (usize i = 0; i < n; ++i) {
        out[i] = as<f32>(0.54 - 0.46 * keel::cos(kTau * as<f64>(i) / nf));
    }
}

Error mel_filterbank(f32 sample_rate, usize num_bands, usize fft_len, MutMatRef<f32> fb,
                     MutArrayRef<f32> center_freqs_hz) noexcept {
    if (!(sample_rate > 0.0f) || !keel::is_finite(sample_rate) || fft_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    if (num_bands == 0) {
        return Error::ok();
    }
    if (num_bands >= Limits<usize>::kMax - 1) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = fft_len / 2 + 1;
    if (fb.rows() != num_bands || fb.cols() != h || center_freqs_hz.size() < num_bands) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch();
    Array<f64> fb64(num_bands * h, scratch.allocator());
    Array<f64> cf64(num_bands, scratch.allocator());
    KEEL_TRY(mel_filterbank(as<f64>(sample_rate), num_bands, fft_len,
                            MutMatRef<f64>(fb64.as_mut_ref(), num_bands, h), cf64.as_mut_ref()));
    f32* dst = fb.data();
    for (usize i = 0; i < fb64.size(); ++i) {
        dst[i] = as<f32>(fb64[i]);
    }
    for (usize b = 0; b < num_bands; ++b) {
        center_freqs_hz[b] = as<f32>(cf64[b]);
    }
    return Error::ok();
}

Error audio_delta(ArrayRef<f32> x, usize window_length, MutArrayRef<f32> y, Allocator* alloc) {
    return audio_delta(x, window_length, ArrayRef<f32>{}, y, MutArrayRef<f32>{}, alloc);
}

Error audio_delta(ArrayRef<f32> x, usize window_length, ArrayRef<f32> zi, MutArrayRef<f32> y,
                  MutArrayRef<f32> zf, Allocator* alloc) {
    if (window_length < 3 || (window_length & 1u) == 0u ||
        window_length > as<usize>(Limits<i64>::kMax)) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    if (y.size() < n) {
        return ErrorCode::InvalidArgument;
    }
    const usize state_len = window_length - 1;
    if (!zi.empty() && zi.size() < state_len) {
        return ErrorCode::InvalidArgument;
    }
    if (!zf.empty() && zf.size() < state_len) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> x64(n, scratch.allocator());
    Array<f64> y64(n, scratch.allocator());
    Array<f64> zi64(zi.empty() ? 0u : state_len, scratch.allocator());
    Array<f64> zf64(zf.empty() ? 0u : state_len, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        x64[i] = as<f64>(x[i]);
    }
    for (usize i = 0; i < zi64.size(); ++i) {
        zi64[i] = as<f64>(zi[i]);
    }
    KEEL_TRY(audio_delta(x64.as_ref(), window_length, zi64.as_ref(), y64.as_mut_ref(),
                         zf64.as_mut_ref(), scratch.allocator()));
    for (usize i = 0; i < n; ++i) {
        y[i] = as<f32>(y64[i]);
    }
    for (usize i = 0; i < zf64.size(); ++i) {
        zf[i] = as<f32>(zf64[i]);
    }
    return Error::ok();
}

Error audio_delta_batch(MatRef<f64> x, usize window_length, ArrayRef<f64> zi, MutMatRef<f64> y,
                        MutMatRef<f64> zf, Allocator* alloc) {
    if (window_length < 3u || (window_length & 1u) == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize rows = x.rows();
    const usize cols = x.cols();
    if (y.rows() != rows || y.cols() != cols) {
        return ErrorCode::InvalidArgument;
    }
    const usize state_len = window_length - 1u;
    const bool have_zi = !zi.empty();
    const bool single_zi = have_zi && (zi.size() == state_len);
    if (have_zi && !single_zi && zi.size() != state_len * cols) {
        return ErrorCode::InvalidArgument;
    }
    const bool have_zf = (zf.rows() != 0u || zf.cols() != 0u);
    if (have_zf && (zf.rows() != state_len || zf.cols() != cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (rows == 0u || cols == 0u) {
        return Error::ok();
    }
    const f64* x_ptr = x.data();
    f64* y_ptr = y.data();
    f64* zf_ptr = have_zf ? zf.data() : nullptr;
    for (usize c = 0u; c < cols; ++c) {
        const ArrayRef<f64> zi_col =
            !have_zi ? ArrayRef<f64>{}
                     : (single_zi ? zi : ArrayRef<f64>(zi.data() + c * state_len, state_len));
        const MutArrayRef<f64> zf_col =
            have_zf ? MutArrayRef<f64>(zf_ptr + c * state_len, state_len) : MutArrayRef<f64>{};
        KEEL_TRY(audio_delta(ArrayRef<f64>(x_ptr + c * rows, rows), window_length, zi_col,
                             MutArrayRef<f64>(y_ptr + c * rows, rows), zf_col, alloc));
    }
    return Error::ok();
}

Error mel_spectrogram(ArrayRef<f64> x, f64 sample_rate, usize num_bands, MutMatRef<f64> s_out,
                      MutArrayRef<f64> f_out, MutArrayRef<f64> t_out, Allocator* alloc) {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || num_bands == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.size();
    const usize win_len = as<usize>(keel::round(sample_rate * 0.03));
    const usize overlap = as<usize>(keel::round(sample_rate * 0.02));
    const usize hop = (win_len > overlap) ? (win_len - overlap) : 1u;
    const usize fft_len = win_len;
    const usize h = fft_len / 2u + 1u;
    const usize num_frames = (n >= win_len && win_len > 0u) ? ((n - win_len) / hop + 1u) : 0u;

    if (s_out.rows() != num_bands || s_out.cols() != num_frames || f_out.size() < num_bands ||
        t_out.size() < num_frames) {
        return ErrorCode::InvalidArgument;
    }
    if (num_frames == 0u || win_len == 0u) {
        return Error::ok();
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> win(win_len, 0.0, scratch.allocator());
    hamming_periodic(win.as_mut_ref());
    f64 sum_w = 0.0;
    for (usize i = 0u; i < win_len; ++i) sum_w += win[i];
    const f64 scale = keel::sqrt(0.5 * sum_w * sum_w);
    if (scale > 0.0) {
        const f64 inv_scale = 1.0 / scale;
        for (usize i = 0u; i < win_len; ++i) win[i] *= inv_scale;
    }

    Array<f64> fb(num_bands * h, 0.0, scratch.allocator());
    KEEL_TRY(mel_filterbank(sample_rate, num_bands, fft_len,
                            MutMatRef<f64>(fb.as_mut_ref(), num_bands, h), f_out));

    for (usize f = 0u; f < num_frames; ++f) {
        t_out[f] = (as<f64>(f * hop) + as<f64>(win_len) * 0.5) / sample_rate;
    }

    Array<f64> frame(win_len, 0.0, scratch.allocator());
    Array<c64> spec(fft_len, c64(0.0, 0.0), scratch.allocator());
    Array<f64> pow_half(h, 0.0, scratch.allocator());
    f64* s_ptr = s_out.data();

    for (usize f = 0u; f < num_frames; ++f) {
        const usize start = f * hop;
        for (usize i = 0u; i < win_len; ++i) {
            frame[i] = x[start + i] * win[i];
        }
        KEEL_TRY(keel::fft::fft_1d_real(frame.as_ref(), spec.as_mut_ref(), scratch.allocator()));
        for (usize k = 0u; k < h; ++k) {
            pow_half[k] = keel::norm(spec[k]);
        }
        for (usize b = 0u; b < num_bands; ++b) {
            f64 acc = 0.0;
            for (usize k = 0u; k < h; ++k) {
                acc += fb[b + k * num_bands] * pow_half[k];
            }
            s_ptr[b + f * num_bands] = acc;
        }
    }
    return Error::ok();
}

Error mel_spectrogram_batch(MatRef<f64> x, f64 sample_rate, const MelSpectrogramOptions& opts,
                            MutVolRef<f64> s_out, MutArrayRef<f64> f_out, MutArrayRef<f64> t_out,
                            Allocator* alloc) {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || opts.num_bands == 0u) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = x.rows();
    const usize num_chan = x.cols();
    const bool use_def_win = opts.window.empty();
    const usize win_len = use_def_win ? as<usize>(keel::round(sample_rate * 0.03))
                                      : opts.window.size();
    if (win_len == 0u) {
        return ErrorCode::InvalidArgument;
    }
    usize overlap = 0u;
    if (opts.overlap == Limits<usize>::kMax) {
        overlap = use_def_win ? as<usize>(keel::round(sample_rate * 0.02))
                              : as<usize>(keel::round(as<f64>(win_len) * 0.5));
        if (overlap >= win_len) {
            overlap = win_len - 1u;
        }
    } else {
        overlap = opts.overlap;
        if (overlap >= win_len) {
            return ErrorCode::InvalidArgument;
        }
    }
    const usize fft_len = (opts.fft_len == 0u) ? win_len : opts.fft_len;
    if (fft_len < win_len || fft_len < 2u) {
        return ErrorCode::InvalidArgument;
    }
    const f64 freq_lo = opts.freq_lo;
    const f64 freq_hi = (opts.freq_hi < 0.0) ? (sample_rate * 0.5) : opts.freq_hi;
    if (!keel::is_finite(freq_lo) || !keel::is_finite(freq_hi) || freq_lo < 0.0 ||
        !(freq_lo < freq_hi) || freq_hi > sample_rate * 0.5 + 1e-9) {
        return ErrorCode::InvalidArgument;
    }

    const usize hop = win_len - overlap;
    const usize num_frames = (n >= win_len) ? ((n - win_len) / hop + 1u) : 0u;
    const usize num_bands = opts.num_bands;
    const usize h = fft_len / 2u + 1u;

    if (s_out.extent(0) != num_bands || s_out.extent(1) != num_frames ||
        s_out.extent(2) != num_chan || f_out.size() < num_bands ||
        t_out.size() < num_frames) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> edges_m(num_bands + 2u, 0.0, scratch.allocator());
    Array<f64> edges_f(num_bands + 2u, 0.0, scratch.allocator());
    const f64 m_lo = hz_to_mel(freq_lo, opts.mel_style);
    const f64 m_hi = hz_to_mel(freq_hi, opts.mel_style);
    const f64 m_step = (m_hi - m_lo) / as<f64>(num_bands + 1u);
    for (usize j = 0u; j < num_bands + 2u; ++j) {
        edges_m[j] = m_lo + m_step * as<f64>(j);
        edges_f[j] = mel_to_hz(edges_m[j], opts.mel_style);
    }
    for (usize b = 0u; b < num_bands; ++b) {
        f_out[b] = edges_f[b + 1u];
    }
    for (usize f = 0u; f < num_frames; ++f) {
        t_out[f] = (as<f64>(f * hop) + as<f64>(win_len) * 0.5) / sample_rate;
    }
    if (num_frames == 0u || num_chan == 0u) {
        return Error::ok();
    }

    Array<f64> win(win_len, 0.0, scratch.allocator());
    if (use_def_win) {
        hamming_periodic(win.as_mut_ref());
    } else {
        for (usize i = 0u; i < win_len; ++i) {
            win[i] = opts.window[i];
        }
    }
    if (opts.window_norm) {
        f64 sum_w = 0.0;
        for (usize i = 0u; i < win_len; ++i) {
            sum_w += win[i];
        }
        const f64 scale = (opts.spectrum_type == MelSpectrumType::Power)
            ? keel::sqrt(0.5 * sum_w * sum_w)
            : (0.5 * sum_w);
        if (scale > 0.0) {
            const f64 inv_scale = 1.0 / scale;
            for (usize i = 0u; i < win_len; ++i) {
                win[i] *= inv_scale;
            }
        }
    }

    Array<f64> fb(num_bands * h, 0.0, scratch.allocator());
    Array<f64> k_mel(opts.fb_domain == FilterBankDomain::Warped ? h : 0u, 0.0, scratch.allocator());
    const f64 fft_f = as<f64>(fft_len);
    if (opts.fb_domain == FilterBankDomain::Warped) {
        for (usize k = 0u; k < h; ++k) {
            k_mel[k] = hz_to_mel(as<f64>(k) * sample_rate / fft_f, opts.mel_style);
        }
    }

    for (usize b = 0u; b < num_bands; ++b) {
        const f64 lo = (opts.fb_domain == FilterBankDomain::Warped) ? edges_m[b] : edges_f[b];
        const f64 ce = (opts.fb_domain == FilterBankDomain::Warped) ? edges_m[b + 1u] : edges_f[b + 1u];
        const f64 hi = (opts.fb_domain == FilterBankDomain::Warped) ? edges_m[b + 2u] : edges_f[b + 2u];
        f64 row_sum = 0.0;
        for (usize k = 0u; k < h; ++k) {
            const f64 pos = (opts.fb_domain == FilterBankDomain::Warped)
                ? k_mel[k]
                : (as<f64>(k) * sample_rate / fft_f);
            f64 val = 0.0;
            if (pos >= lo && pos <= ce && ce > lo) {
                val = (pos - lo) / (ce - lo);
            } else if (pos > ce && pos <= hi && hi > ce) {
                val = (hi - pos) / (hi - ce);
            }
            fb[b + k * num_bands] = val;
            row_sum += val;
        }
        f64 norm_scale = 1.0;
        if (opts.fb_norm == FilterBankNorm::Bandwidth) {
            const f64 bw = edges_f[b + 2u] - edges_f[b];
            norm_scale = (bw > 0.0) ? (2.0 / bw) : 1.0;
        } else if (opts.fb_norm == FilterBankNorm::Area) {
            norm_scale = (row_sum > 0.0) ? (1.0 / row_sum) : 1.0;
        }
        if (norm_scale != 1.0) {
            for (usize k = 0u; k < h; ++k) {
                fb[b + k * num_bands] *= norm_scale;
            }
        }
    }

    KEEL_TRY_ASSIGN(fft::FftPlan1D plan, fft::FftPlan1D::create(fft_len, scratch.allocator()));
    Array<f64> frame(fft_len, 0.0, scratch.allocator());
    Array<c64> half_spec(h, c64(0.0, 0.0), scratch.allocator());
    Array<f64> spec_val(h, 0.0, scratch.allocator());
    const f64 log_floor = keel::log10(Limits<f64>::kMinPositive);
    f64* s_ptr = s_out.data();
    const usize page_stride = num_bands * num_frames;
    const f64* x_ptr = x.data();

    for (usize ch = 0u; ch < num_chan; ++ch) {
        const f64* x_ch = x_ptr + ch * n;
        f64* s_ch = s_ptr + ch * page_stride;
        for (usize f = 0u; f < num_frames; ++f) {
            const usize start = f * hop;
            for (usize i = 0u; i < win_len; ++i) {
                frame[i] = x_ch[start + i] * win[i];
            }
            for (usize i = win_len; i < fft_len; ++i) {
                frame[i] = 0.0;
            }
            KEEL_TRY(plan.exec_rfft(frame.as_ref(), half_spec.as_mut_ref()));
            if (opts.spectrum_type == MelSpectrumType::Power) {
                for (usize k = 0u; k < h; ++k) {
                    spec_val[k] = keel::norm(half_spec[k]);
                }
            } else {
                for (usize k = 0u; k < h; ++k) {
                    spec_val[k] = keel::abs(half_spec[k]);
                }
            }
            f64* out_col = s_ch + f * num_bands;
            for (usize b = 0u; b < num_bands; ++b) {
                out_col[b] = 0.0;
            }
            for (usize k = 0u; k < h; ++k) {
                const f64 sk = spec_val[k];
                const f64* fb_col = fb.data() + k * num_bands;
                for (usize b = 0u; b < num_bands; ++b) {
                    out_col[b] += fb_col[b] * sk;
                }
            }
            if (opts.apply_log) {
                for (usize b = 0u; b < num_bands; ++b) {
                    out_col[b] = (out_col[b] > 0.0)
                        ? keel::max(log_floor, keel::log10(out_col[b]))
                        : log_floor;
                }
            }
        }
    }
    return Error::ok();
}

} // namespace stem::audio
