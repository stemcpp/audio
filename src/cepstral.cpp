#include "stem/audio.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::audio {

namespace {

struct FrameGeometry {
    usize win_len = 0;
    usize overlap = 0;
    usize hop = 1;
    usize num_frames = 0;
};

[[nodiscard]] bool mul_overflows(usize a, usize b) noexcept {
    return a != 0 && b > Limits<usize>::kMax / a;
}

FrameGeometry compute_frame_geometry(usize num_samples, f64 sample_rate, f64 win_sec,
                                     f64 overlap_sec) noexcept {
    FrameGeometry g{};
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || !(win_sec > 0.0) ||
        !keel::is_finite(win_sec) || !(overlap_sec >= 0.0) || !keel::is_finite(overlap_sec)) {
        return g;
    }
    const f64 w_f = sample_rate * win_sec;
    const f64 o_f = sample_rate * overlap_sec;
    constexpr f64 kMaxSafeSamples = 4503599627370496.0; // 2^52
    if (!keel::is_finite(w_f) || !keel::is_finite(o_f) || w_f >= kMaxSafeSamples ||
        o_f >= kMaxSafeSamples) {
        return g;
    }
    const i64 w_i = keel::round_i64(w_f);
    const i64 o_i = keel::round_i64(o_f);
    if (w_i <= 0) {
        return g;
    }
    g.win_len = as<usize>(w_i);
    g.overlap = (o_i > 0) ? as<usize>(o_i) : 0;
    if (g.overlap >= g.win_len) {
        g.overlap = g.win_len - 1;
    }
    g.hop = (g.win_len > g.overlap) ? (g.win_len - g.overlap) : 1;
    g.num_frames = (num_samples >= g.win_len) ? ((num_samples - g.win_len) / g.hop + 1) : 0;
    return g;
}

[[nodiscard]] bool valid_rectification(CepstralRectification rect) noexcept {
    return rect == CepstralRectification::Log || rect == CepstralRectification::CubicRoot ||
           rect == CepstralRectification::None;
}

f64 rectify_value(f64 v, CepstralRectification rect, f64 log_floor) noexcept {
    switch (rect) {
    case CepstralRectification::Log: {
        const f64 r = (v > 0.0) ? keel::log10(v) : log_floor;
        return (r < log_floor) ? log_floor : r;
    }
    case CepstralRectification::CubicRoot:
        return keel::cbrt(v);
    case CepstralRectification::None:
        return v;
    }
    return v;
}

[[nodiscard]] f64 safe_log_frame_energy(const f64* x, usize len) noexcept {
    f64 max_abs = 0.0;
    for (usize i = 0; i < len; ++i) {
        const f64 ax = keel::abs(x[i]);
        if (keel::is_nan(ax)) {
            return kNaN;
        }
        if (ax > max_abs) {
            max_abs = ax;
        }
    }
    if (max_abs == 0.0) {
        return keel::log(Limits<f64>::kMinPositive);
    }
    if (keel::is_inf(max_abs)) {
        return kInf;
    }
    const f64 inv = 1.0 / max_abs;
    f64 scaled_energy = 0.0;
    for (usize i = 0; i < len; ++i) {
        const f64 v = x[i] * inv;
        scaled_energy += v * v;
    }
    return 2.0 * keel::log(max_abs) + keel::log(scaled_energy);
}

void build_dct2_basis(usize num_bands, usize num_coeffs,
                      MutArrayRef<f64> basis_col_major) noexcept {
    const f64 l_f = as<f64>(num_bands);
    const f64 a = keel::sqrt(1.0 / l_f);
    const f64 b = keel::sqrt(2.0 / l_f);
    for (usize l = 0; l < num_bands; ++l) {
        basis_col_major[0 + l * num_coeffs] = a;
    }
    for (usize l = 0; l < num_bands; ++l) {
        const f64 lc = as<f64>(l) + 0.5;
        for (usize n = 1; n < num_coeffs; ++n) {
            basis_col_major[n + l * num_coeffs] = b * keel::cos(kPi * as<f64>(n) * lc / l_f);
        }
    }
}

Error compute_deltas(MatRef<f64> coeffs, MutMatRef<f64> delta, MutMatRef<f64> delta_delta,
                     Allocator* scratch_alloc) {
    const usize num_frames = coeffs.rows();
    const usize num_cols = coeffs.cols();
    const usize total = num_frames * num_cols;
    const bool want_d = !delta.empty();
    const bool want_dd = !delta_delta.empty();
    if (!want_d && !want_dd) {
        return Error::ok();
    }
    if (want_d && (delta.rows() != num_frames || delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (want_dd && (delta_delta.rows() != num_frames || delta_delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }

    Array<f64> temp_d(want_d ? 0 : total, scratch_alloc);
    f64* d_ptr = want_d ? delta.data() : temp_d.data();

    for (usize c = 0; c < num_cols; ++c) {
        const ArrayRef<f64> src_col(coeffs.data() + c * num_frames, num_frames);
        const MutArrayRef<f64> dst_col(d_ptr + c * num_frames, num_frames);
        KEEL_TRY(audio_delta(src_col, 9, dst_col, scratch_alloc));
    }

    if (want_dd) {
        for (usize c = 0; c < num_cols; ++c) {
            const ArrayRef<f64> src_col(d_ptr + c * num_frames, num_frames);
            const MutArrayRef<f64> dst_col(delta_delta.data() + c * num_frames, num_frames);
            KEEL_TRY(audio_delta(src_col, 9, dst_col, scratch_alloc));
        }
    }
    return Error::ok();
}

struct GammatoneStageCoeffs {
    f64 a0 = 0.0;
    f64 a11 = 0.0;
    f64 a12 = 0.0;
    f64 a13 = 0.0;
    f64 a14 = 0.0;
    f64 b1 = 0.0;
    f64 b2 = 0.0;
    f64 gain = 0.0;
};

GammatoneStageCoeffs compute_gammatone_stage_coeffs(f64 cf, f64 sample_rate) noexcept {
    GammatoneStageCoeffs c{};
    const f64 t = 1.0 / sample_rate;
    constexpr f64 kEarQ = 9.26449;
    constexpr f64 kMinBw = 24.7;
    const f64 two_pow_1p5 = keel::pow(2.0, 1.5);
    const f64 s32a = keel::sqrt(3.0 + two_pow_1p5);
    const f64 s32b = keel::sqrt(3.0 - two_pow_1p5);

    const f64 erb = cf / kEarQ + kMinBw;
    const f64 b_rad = 1.019 * kTau * erb;
    const f64 cos_arg = kTau * cf * t;
    const f64 cos_t = keel::cos(cos_arg);
    const f64 sin_t = keel::sin(cos_arg);
    const f64 exp_mbt = keel::exp(-b_rad * t);
    const f64 exp_m2bt = keel::exp(-2.0 * b_rad * t);

    c.a0 = t;
    c.a11 = -(2.0 * t * cos_t * exp_mbt + 2.0 * s32a * t * sin_t * exp_mbt) * 0.5;
    c.a12 = -(2.0 * t * cos_t * exp_mbt - 2.0 * s32a * t * sin_t * exp_mbt) * 0.5;
    c.a13 = -(2.0 * t * cos_t * exp_mbt + 2.0 * s32b * t * sin_t * exp_mbt) * 0.5;
    c.a14 = -(2.0 * t * cos_t * exp_mbt - 2.0 * s32b * t * sin_t * exp_mbt) * 0.5;
    c.b1 = -2.0 * cos_t * exp_mbt;
    c.b2 = exp_m2bt;

    const c64 exp4j = keel::exp(c64(0.0, 2.0 * cos_arg));
    const c64 exp_2j = keel::exp(c64(0.0, cos_arg)) * exp_mbt;
    const c64 term1 = -2.0 * exp4j * t + 2.0 * exp_2j * t * (cos_t - s32b * sin_t);
    const c64 term2 = -2.0 * exp4j * t + 2.0 * exp_2j * t * (cos_t + s32b * sin_t);
    const c64 term3 = -2.0 * exp4j * t + 2.0 * exp_2j * t * (cos_t - s32a * sin_t);
    const c64 term4 = -2.0 * exp4j * t + 2.0 * exp_2j * t * (cos_t + s32a * sin_t);
    const c64 denom_simple =
        -2.0 * exp_m2bt - 2.0 * exp4j + 2.0 * (c64(1.0, 0.0) + exp4j) * exp_mbt;
    const c64 denom2 = denom_simple * denom_simple;
    const c64 denom4 = denom2 * denom2;
    c.gain = keel::abs((term1 * term2 * term3 * term4) / denom4);
    return c;
}

void filter_biquad_1num_df2t(const f64* in, f64* out, usize n, f64 b0, f64 b1,
                             f64 a1, f64 a2) noexcept {
    f64 s1 = 0.0;
    f64 s2 = 0.0;
    for (usize i = 0u; i < n; ++i) {
        const f64 u = in[i];
        const f64 y = b0 * u + s1;
        s1 = b1 * u - a1 * y + s2;
        s2 = -a2 * y;
        out[i] = y;
    }
}

struct ResolvedCepstralGeom {
    usize win_len = 0;
    usize overlap = 0;
    usize hop = 1;
    usize fft_len = 0;
    usize num_frames = 0;
    usize num_cols = 0;
    bool use_default_win = true;
};

Error resolve_cepstral_geom(usize num_samples, f64 sample_rate, const CepstralPipeOptions& opts,
                            ResolvedCepstralGeom& g) noexcept {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || opts.num_coeffs <= 1u ||
        opts.num_coeffs == Limits<usize>::kMax || opts.delta_window_length < 3u ||
        (opts.delta_window_length & 1u) == 0u) {
        return ErrorCode::InvalidArgument;
    }
    g.use_default_win = opts.window.empty();
    g.win_len = g.use_default_win ? as<usize>(keel::round(sample_rate * 0.03))
                                  : opts.window.size();
    if (g.win_len == 0u) {
        return ErrorCode::InvalidArgument;
    }
    if (opts.overlap == Limits<usize>::kMax) {
        g.overlap = g.use_default_win ? as<usize>(keel::round(sample_rate * 0.02))
                                      : as<usize>(keel::round(as<f64>(g.win_len) * 0.5));
        if (g.overlap >= g.win_len) {
            g.overlap = g.win_len - 1u;
        }
    } else {
        g.overlap = opts.overlap;
        if (g.overlap >= g.win_len) {
            return ErrorCode::InvalidArgument;
        }
    }
    g.fft_len = (opts.fft_len == 0u) ? g.win_len : opts.fft_len;
    if (g.fft_len < g.win_len || g.fft_len < 2u) {
        return ErrorCode::InvalidArgument;
    }
    g.hop = g.win_len - g.overlap;
    g.num_frames = (num_samples >= g.win_len) ? ((num_samples - g.win_len) / g.hop + 1u) : 0u;
    g.num_cols = (opts.log_energy == LogEnergyMode::Append) ? (opts.num_coeffs + 1u) : opts.num_coeffs;
    return Error::ok();
}

Error assemble_cepstral_and_deltas(usize num_frames, usize num_coeffs, usize num_cols,
                                   const CepstralPipeOptions& opts, const f64* cep_ch,
                                   const f64* log_e, f64* coeffs_ch, f64* delta_ch,
                                   f64* dd_ch, Allocator* scratch_alloc) {
    if (opts.log_energy == LogEnergyMode::Append) {
        for (usize f = 0u; f < num_frames; ++f) {
            coeffs_ch[f] = log_e[f];
        }
        for (usize n = 0u; n < num_coeffs; ++n) {
            for (usize f = 0u; f < num_frames; ++f) {
                coeffs_ch[f + (n + 1u) * num_frames] = cep_ch[f + n * num_frames];
            }
        }
    } else if (opts.log_energy == LogEnergyMode::Replace) {
        for (usize f = 0u; f < num_frames; ++f) {
            coeffs_ch[f] = log_e[f];
        }
        for (usize n = 1u; n < num_coeffs; ++n) {
            for (usize f = 0u; f < num_frames; ++f) {
                coeffs_ch[f + n * num_frames] = cep_ch[f + n * num_frames];
            }
        }
    } else {
        for (usize n = 0u; n < num_coeffs; ++n) {
            for (usize f = 0u; f < num_frames; ++f) {
                coeffs_ch[f + n * num_frames] = cep_ch[f + n * num_frames];
            }
        }
    }

    const bool want_d = (delta_ch != nullptr);
    const bool want_dd = (dd_ch != nullptr);
    if (!want_d && !want_dd) {
        return Error::ok();
    }
    Array<f64> temp_d(want_d ? 0u : (num_frames * num_cols), scratch_alloc);
    f64* d_ptr = want_d ? delta_ch : temp_d.data();
    const MatRef<f64> c_mat(ArrayRef<f64>(coeffs_ch, num_frames * num_cols), num_frames, num_cols);
    KEEL_TRY(audio_delta_batch(
        c_mat, opts.delta_window_length, {},
        MutMatRef<f64>(MutArrayRef<f64>(d_ptr, num_frames * num_cols), num_frames, num_cols),
        {}, scratch_alloc));
    if (want_dd) {
        const MatRef<f64> d_mat(ArrayRef<f64>(d_ptr, num_frames * num_cols), num_frames, num_cols);
        KEEL_TRY(audio_delta_batch(
            d_mat, opts.delta_window_length, {},
            MutMatRef<f64>(MutArrayRef<f64>(dd_ch, num_frames * num_cols), num_frames, num_cols),
            {}, scratch_alloc));
    }
    return Error::ok();
}

} // namespace

usize audio_frame_count(usize num_samples, f64 sample_rate, f64 win_sec,
                        f64 overlap_sec) noexcept {
    return compute_frame_geometry(num_samples, sample_rate, win_sec, overlap_sec).num_frames;
}

Error slaney_mel_band_edges(MutArrayRef<f64> edges) noexcept {
    const usize num_edges = edges.size();
    if (num_edges < 3) {
        return ErrorCode::InvalidArgument;
    }
    constexpr f64 kFactor = 133.33333333333333;
    const usize lin_end = (num_edges < 13) ? num_edges : 13;
    for (usize i = 0; i < lin_end; ++i) {
        edges[i] = kFactor + (kFactor * 0.5) * as<f64>(i);
    }
    for (usize i = lin_end; i < num_edges; ++i) {
        edges[i] = edges[i - 1] * 1.0711703;
    }
    return Error::ok();
}

Error slaney_mel_filterbank(f64 sample_rate, usize fft_len, ArrayRef<f64> edges,
                            MutMatRef<f64> fb) noexcept {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || fft_len == 0 ||
        edges.size() < 3) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = fft_len / 2 + 1;
    const usize num_bands = edges.size() - 2;
    if (fb.rows() != num_bands || fb.cols() != h) {
        return ErrorCode::InvalidArgument;
    }

    f64* fb_ptr = fb.data();
    const usize total = num_bands * h;
    for (usize i = 0; i < total; ++i) {
        fb_ptr[i] = 0.0;
    }

    const f64 bin_to_hz = sample_rate / as<f64>(fft_len);
    for (usize k = 0; k < num_bands; ++k) {
        const f64 left = edges[k];
        const f64 centre = edges[k + 1];
        const f64 right = edges[k + 2];
        if (!keel::is_finite(left) || !keel::is_finite(centre) || !keel::is_finite(right)) {
            continue;
        }

        const f64 rise_w = centre - left;
        const f64 fall_w = right - centre;
        const f64 base_w = right - left;
        if (!(rise_w > 0.0) || !(fall_w > 0.0) || !(base_w > 0.0)) {
            continue;
        }

        const f64 norm = 2.0 / base_w;
        for (usize j = 0; j < h; ++j) {
            const f64 f = as<f64>(j) * bin_to_hz;
            const f64 rise = (f - left) / rise_w;
            const f64 fall = (right - f) / fall_w;
            f64 w = (rise < fall) ? rise : fall;
            if (w < 0.0) {
                w = 0.0;
            }
            fb_ptr[k + j * num_bands] = w * norm;
        }
    }
    return Error::ok();
}

Error gammatone_filterbank(f64 sample_rate, ArrayRef<f64> center_freqs_hz, usize fft_len,
                           MutMatRef<f64> fb) noexcept {
    return gammatone_filterbank(sample_rate, center_freqs_hz, fft_len, true, fb);
}

Error gammatone_filterbank(f64 sample_rate, ArrayRef<f64> center_freqs_hz, usize fft_len,
                           bool bandwidth_normalize, MutMatRef<f64> fb) noexcept {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || fft_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_bands = center_freqs_hz.size();
    if (num_bands == 0) {
        return Error::ok();
    }
    const usize h = fft_len / 2 + 1;
    if (fb.rows() != num_bands || fb.cols() != h) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < num_bands; ++i) {
        const f64 cf = center_freqs_hz[i];
        if (!keel::is_finite(cf) || cf < 0.0) {
            return ErrorCode::InvalidArgument;
        }
    }

    f64* fb_ptr = fb.data();
    const c64 j(0.0, 1.0);

    for (usize i = 0; i < num_bands; ++i) {
        const f64 cf = center_freqs_hz[i];
        const GammatoneStageCoeffs gc = compute_gammatone_stage_coeffs(cf, sample_rate);

        if (!(gc.gain > 0.0) || !keel::is_finite(gc.gain)) {
            for (usize k = 0; k < h; ++k) {
                fb_ptr[i + k * num_bands] = 0.0;
            }
            continue;
        }

        const f64 b0_1 = gc.a0 / gc.gain;
        const f64 b1_1 = gc.a11 / gc.gain;

        f64 scale = 1.0;
        if (bandwidth_normalize) {
            const f64 bw = 1.019 * 24.7 * (0.00437 * cf + 1.0);
            scale = (bw > 0.0) ? (2.0 / bw) : 0.0;
        }

        const f64 nfft_f = as<f64>(fft_len);
        for (usize k = 0; k < h; ++k) {
            const f64 w = -kTau * as<f64>(k) / nfft_f;
            const c64 zinv = keel::exp(j * w);
            const c64 zinv2 = zinv * zinv;
            const c64 den = c64(1.0, 0.0) + gc.b1 * zinv + gc.b2 * zinv2;
            const c64 den2 = den * den;
            const c64 den4 = den2 * den2;
            const c64 num1 = c64(b0_1, 0.0) + b1_1 * zinv;
            const c64 num2 = c64(gc.a0, 0.0) + gc.a12 * zinv;
            const c64 num3 = c64(gc.a0, 0.0) + gc.a13 * zinv;
            const c64 num4 = c64(gc.a0, 0.0) + gc.a14 * zinv;
            const c64 h_tot = (num1 * num2 * num3 * num4) / den4;
            fb_ptr[i + k * num_bands] = keel::abs(h_tot) * scale;
        }
    }
    return Error::ok();
}

namespace {

template <typename T>
Error cepstral_coefficients_paged_impl(const T* s_ptr, usize num_bands, usize num_frames,
                                       usize num_pages, usize num_coeffs,
                                       CepstralRectification rect, T* c_ptr,
                                       Allocator* alloc) {
    if (num_coeffs <= 1 || !valid_rectification(rect) ||
        num_bands == 0 || num_frames == 0 || num_pages == 0) {
        return ErrorCode::InvalidArgument;
    }
    if (mul_overflows(num_bands, num_frames) || mul_overflows(num_frames, num_coeffs) ||
        mul_overflows(num_coeffs, num_bands)) {
        return ErrorCode::InvalidArgument;
    }
    const usize page_in = num_bands * num_frames;
    const usize page_out = num_frames * num_coeffs;
    if (mul_overflows(page_in, num_pages) || mul_overflows(page_out, num_pages)) {
        return ErrorCode::InvalidArgument;
    }
    const usize in_total = page_in * num_pages;

    if (rect != CepstralRectification::None) {
        for (usize i = 0; i < in_total; ++i) {
            if (!(as<f64>(s_ptr[i]) >= 0.0)) {
                return ErrorCode::InvalidArgument;
            }
        }
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> basis(num_coeffs * num_bands, scratch.allocator());
    build_dct2_basis(num_bands, num_coeffs, basis.as_mut_ref());

    const f64 min_pos = IsSame<T, f32> ? as<f64>(Limits<f32>::kMinPositive)
                                       : Limits<f64>::kMinPositive;
    const f64 log_floor = keel::log10(min_pos);
    Array<T> rectified(in_total, scratch.allocator());
    for (usize i = 0; i < in_total; ++i) {
        rectified[i] = as<T>(rectify_value(as<f64>(s_ptr[i]), rect, log_floor));
    }

    for (usize pg = 0; pg < num_pages; ++pg) {
        const T* rec_pg = rectified.data() + pg * page_in;
        T* out_pg = c_ptr + pg * page_out;
        for (usize a = 0; a < num_frames; ++a) {
            const usize s_base = a * num_bands;
            for (usize k = 0; k < num_coeffs; ++k) {
                T acc = as<T>(0);
                for (usize l = 0; l < num_bands; ++l) {
                    acc += as<T>(basis[k + l * num_coeffs]) * rec_pg[s_base + l];
                }
                out_pg[a + k * num_frames] = acc;
            }
        }
    }
    return Error::ok();
}

} // namespace

Error cepstral_coefficients(MatRef<f64> spectra, usize num_coeffs, MutMatRef<f64> coeffs,
                            Allocator* alloc) {
    return cepstral_coefficients(spectra, num_coeffs, CepstralRectification::Log, coeffs, alloc);
}

Error cepstral_coefficients(MatRef<f64> spectra, usize num_coeffs, CepstralRectification rect,
                            MutMatRef<f64> coeffs, Allocator* alloc) {
    if (spectra.empty() || coeffs.rows() != spectra.cols() || coeffs.cols() != num_coeffs) {
        return ErrorCode::InvalidArgument;
    }
    return cepstral_coefficients_paged_impl<f64>(
        spectra.data(), spectra.rows(), spectra.cols(), 1u, num_coeffs, rect, coeffs.data(), alloc);
}

Error cepstral_coefficients(MatRef<f32> spectra, usize num_coeffs, MutMatRef<f32> coeffs,
                            Allocator* alloc) {
    return cepstral_coefficients(spectra, num_coeffs, CepstralRectification::Log, coeffs, alloc);
}

Error cepstral_coefficients(MatRef<f32> spectra, usize num_coeffs, CepstralRectification rect,
                            MutMatRef<f32> coeffs, Allocator* alloc) {
    if (spectra.empty() || coeffs.rows() != spectra.cols() || coeffs.cols() != num_coeffs) {
        return ErrorCode::InvalidArgument;
    }
    return cepstral_coefficients_paged_impl<f32>(
        spectra.data(), spectra.rows(), spectra.cols(), 1u, num_coeffs, rect, coeffs.data(), alloc);
}

Error cepstral_coefficients(VolRef<f64> spectra, usize num_coeffs, MutVolRef<f64> coeffs,
                            Allocator* alloc) {
    return cepstral_coefficients(spectra, num_coeffs, CepstralRectification::Log, coeffs, alloc);
}

Error cepstral_coefficients(VolRef<f64> spectra, usize num_coeffs, CepstralRectification rect,
                            MutVolRef<f64> coeffs, Allocator* alloc) {
    if (spectra.empty() || coeffs.extent(0) != spectra.extent(1) ||
        coeffs.extent(1) != num_coeffs || coeffs.extent(2) != spectra.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return cepstral_coefficients_paged_impl<f64>(
        spectra.data(), spectra.extent(0), spectra.extent(1), spectra.extent(2), num_coeffs, rect,
        coeffs.data(), alloc);
}

Error cepstral_coefficients(VolRef<f32> spectra, usize num_coeffs, MutVolRef<f32> coeffs,
                            Allocator* alloc) {
    return cepstral_coefficients(spectra, num_coeffs, CepstralRectification::Log, coeffs, alloc);
}

Error cepstral_coefficients(VolRef<f32> spectra, usize num_coeffs, CepstralRectification rect,
                            MutVolRef<f32> coeffs, Allocator* alloc) {
    if (spectra.empty() || coeffs.extent(0) != spectra.extent(1) ||
        coeffs.extent(1) != num_coeffs || coeffs.extent(2) != spectra.extent(2)) {
        return ErrorCode::InvalidArgument;
    }
    return cepstral_coefficients_paged_impl<f32>(
        spectra.data(), spectra.extent(0), spectra.extent(1), spectra.extent(2), num_coeffs, rect,
        coeffs.data(), alloc);
}

Error mfcc(ArrayRef<f64> x, f64 sample_rate, usize num_coeffs, MutMatRef<f64> coeffs,
           MutMatRef<f64> delta, MutMatRef<f64> delta_delta, Allocator* alloc) {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || num_coeffs <= 1 ||
        num_coeffs == Limits<usize>::kMax) {
        return ErrorCode::InvalidArgument;
    }

    const FrameGeometry fg = compute_frame_geometry(x.size(), sample_rate, 0.03, 0.02);
    if (fg.num_frames == 0 || fg.win_len == 0) {
        return Error::ok();
    }
    const usize num_cols = num_coeffs + 1;
    constexpr usize kNumEdges = 42;
    constexpr usize kNumBands = kNumEdges - 2;
    if (mul_overflows(fg.num_frames, num_cols) || mul_overflows(kNumBands, fg.num_frames)) {
        return ErrorCode::Overflow;
    }
    if (coeffs.rows() != fg.num_frames || coeffs.cols() != num_cols) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta.empty() && (delta.rows() != fg.num_frames || delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta.empty() &&
        (delta_delta.rows() != fg.num_frames || delta_delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    const usize fft_len = fg.win_len;
    const usize h = fft_len / 2 + 1;
    if (mul_overflows(kNumBands, h)) {
        return ErrorCode::Overflow;
    }

    Array<f64> win(fg.win_len, scratch.allocator());
    hamming_periodic(win.as_mut_ref());

    Array<f64> edges(kNumEdges, scratch.allocator());
    KEEL_TRY(slaney_mel_band_edges(edges.as_mut_ref()));

    Array<f64> fb(kNumBands * h, scratch.allocator());
    KEEL_TRY(slaney_mel_filterbank(sample_rate, fft_len, edges.as_ref(),
                                   MutMatRef<f64>(fb.as_mut_ref(), kNumBands, h)));

    KEEL_TRY_ASSIGN(fft::FftPlan1D plan, fft::FftPlan1D::create(fft_len, scratch.allocator()));

    Array<f64> frame(fg.win_len, scratch.allocator());
    Array<c64> half_spec(h, scratch.allocator());
    Array<f64> mag(h, scratch.allocator());
    Array<f64> mel_mag(kNumBands * fg.num_frames, 0.0, scratch.allocator());
    Array<f64> log_e(fg.num_frames, scratch.allocator());

    for (usize f = 0; f < fg.num_frames; ++f) {
        const usize start = f * fg.hop;
        log_e[f] = safe_log_frame_energy(x.data() + start, fg.win_len);
        for (usize i = 0; i < fg.win_len; ++i) {
            frame[i] = x[start + i] * win[i];
        }

        KEEL_TRY(plan.exec_rfft(frame.as_ref(), half_spec.as_mut_ref()));
        for (usize j = 0; j < h; ++j) {
            mag[j] = keel::abs(half_spec[j]);
        }

        f64* mel_col = mel_mag.data() + f * kNumBands;
        for (usize j = 0; j < h; ++j) {
            const f64 mj = mag[j];
            const f64* fb_col = fb.data() + j * kNumBands;
            for (usize b = 0; b < kNumBands; ++b) {
                mel_col[b] += fb_col[b] * mj;
            }
        }
    }

    Array<f64> cep(fg.num_frames * num_coeffs, scratch.allocator());
    KEEL_TRY(cepstral_coefficients(MatRef<f64>(mel_mag.as_ref(), kNumBands, fg.num_frames),
                                   num_coeffs, CepstralRectification::Log,
                                   MutMatRef<f64>(cep.as_mut_ref(), fg.num_frames, num_coeffs),
                                   scratch.allocator()));

    f64* c_ptr = coeffs.data();
    for (usize f = 0; f < fg.num_frames; ++f) {
        c_ptr[f] = log_e[f];
    }
    for (usize n = 0; n < num_coeffs; ++n) {
        for (usize f = 0; f < fg.num_frames; ++f) {
            c_ptr[f + (n + 1) * fg.num_frames] = cep[f + n * fg.num_frames];
        }
    }

    return compute_deltas(MatRef<f64>(ArrayRef<f64>(c_ptr, fg.num_frames * num_cols), fg.num_frames,
                                      num_cols),
                          delta, delta_delta, scratch.allocator());
}

Error gtcc(ArrayRef<f64> x, f64 sample_rate, usize num_coeffs, MutMatRef<f64> coeffs,
           MutMatRef<f64> delta, MutMatRef<f64> delta_delta, Allocator* alloc) {
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || num_coeffs <= 1 ||
        num_coeffs == Limits<usize>::kMax) {
        return ErrorCode::InvalidArgument;
    }

    const FrameGeometry fg = compute_frame_geometry(x.size(), sample_rate, 0.03, 0.02);
    const f64 f_low = 50.0;
    const f64 f_high = sample_rate * 0.5;
    const f64 low_erb = hz_to_erb(f_low);
    const f64 high_erb = hz_to_erb(f_high);
    const f64 diff_erb = keel::ceil(high_erb - low_erb);
    const usize num_bands = (diff_erb > 0.0) ? as<usize>(diff_erb) : 0;

    if (fg.num_frames == 0 || fg.win_len == 0 || num_bands == 0) {
        return Error::ok();
    }
    const usize num_cols = num_coeffs + 1;
    const usize fft_len = fg.win_len;
    const usize h = fft_len / 2 + 1;
    if (mul_overflows(fg.num_frames, num_cols) || mul_overflows(num_bands, h) ||
        mul_overflows(num_bands, fg.num_frames)) {
        return ErrorCode::Overflow;
    }
    if (coeffs.rows() != fg.num_frames || coeffs.cols() != num_cols) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta.empty() && (delta.rows() != fg.num_frames || delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta.empty() &&
        (delta_delta.rows() != fg.num_frames || delta_delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);

    Array<f64> win(fg.win_len, scratch.allocator());
    hamming_periodic(win.as_mut_ref());

    Array<f64> fc(num_bands, scratch.allocator());
    if (num_bands == 1) {
        fc[0] = erb_to_hz(low_erb);
    } else {
        const f64 step = (high_erb - low_erb) / as<f64>(num_bands - 1);
        for (usize i = 0; i < num_bands; ++i) {
            fc[i] = erb_to_hz(low_erb + step * as<f64>(i));
        }
    }

    Array<f64> bank(num_bands * h, scratch.allocator());
    KEEL_TRY(gammatone_filterbank(sample_rate, fc.as_ref(), fft_len, true,
                                  MutMatRef<f64>(bank.as_mut_ref(), num_bands, h)));

    KEEL_TRY_ASSIGN(fft::FftPlan1D plan, fft::FftPlan1D::create(fft_len, scratch.allocator()));

    Array<f64> frame(fg.win_len, scratch.allocator());
    Array<c64> half_spec(h, scratch.allocator());
    Array<f64> mag(h, scratch.allocator());
    Array<f64> band_mag(num_bands * fg.num_frames, 0.0, scratch.allocator());
    Array<f64> log_e(fg.num_frames, scratch.allocator());

    const bool nyquist_single = ((fft_len & 1u) == 0u);
    for (usize f = 0; f < fg.num_frames; ++f) {
        const usize start = f * fg.hop;
        log_e[f] = safe_log_frame_energy(x.data() + start, fg.win_len);
        for (usize i = 0; i < fg.win_len; ++i) {
            frame[i] = x[start + i] * win[i];
        }

        KEEL_TRY(plan.exec_rfft(frame.as_ref(), half_spec.as_mut_ref()));
        for (usize j = 0; j < h; ++j) {
            mag[j] = keel::abs(half_spec[j]);
        }

        f64* bm_col = band_mag.data() + f * num_bands;
        const f64 m0 = mag[0];
        for (usize b = 0; b < num_bands; ++b) {
            bm_col[b] = bank[b] * m0;
        }
        for (usize k = 1; k + 1 < h; ++k) {
            const f64 mk = 2.0 * mag[k];
            const f64* bank_col = bank.data() + k * num_bands;
            for (usize b = 0; b < num_bands; ++b) {
                bm_col[b] += bank_col[b] * mk;
            }
        }
        if (h > 1) {
            const f64 m_last = nyquist_single ? mag[h - 1] : (2.0 * mag[h - 1]);
            const f64* bank_col = bank.data() + (h - 1) * num_bands;
            for (usize b = 0; b < num_bands; ++b) {
                bm_col[b] += bank_col[b] * m_last;
            }
        }
    }

    Array<f64> cep(fg.num_frames * num_coeffs, scratch.allocator());
    KEEL_TRY(cepstral_coefficients(MatRef<f64>(band_mag.as_ref(), num_bands, fg.num_frames),
                                   num_coeffs, CepstralRectification::Log,
                                   MutMatRef<f64>(cep.as_mut_ref(), fg.num_frames, num_coeffs),
                                   scratch.allocator()));

    f64* c_ptr = coeffs.data();
    for (usize f = 0; f < fg.num_frames; ++f) {
        c_ptr[f] = log_e[f];
    }
    for (usize n = 0; n < num_coeffs; ++n) {
        for (usize f = 0; f < fg.num_frames; ++f) {
            c_ptr[f + (n + 1) * fg.num_frames] = cep[f + n * fg.num_frames];
        }
    }

    return compute_deltas(MatRef<f64>(ArrayRef<f64>(c_ptr, fg.num_frames * num_cols), fg.num_frames,
                                      num_cols),
                          delta, delta_delta, scratch.allocator());
}

Error slaney_mel_band_edges(MutArrayRef<f32> edges) noexcept {
    if (edges.size() < 3) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch();
    Array<f64> e64(edges.size(), scratch.allocator());
    KEEL_TRY(slaney_mel_band_edges(e64.as_mut_ref()));
    for (usize i = 0; i < edges.size(); ++i) {
        edges[i] = as<f32>(e64[i]);
    }
    return Error::ok();
}

Error slaney_mel_filterbank(f32 sample_rate, usize fft_len, ArrayRef<f32> edges,
                            MutMatRef<f32> fb) noexcept {
    if (!(sample_rate > 0.0f) || !keel::is_finite(sample_rate) || fft_len == 0 ||
        edges.size() < 3) {
        return ErrorCode::InvalidArgument;
    }
    const usize h = fft_len / 2 + 1;
    const usize num_bands = edges.size() - 2;
    if (fb.rows() != num_bands || fb.cols() != h) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch();
    Array<f64> e64(edges.size(), scratch.allocator());
    for (usize i = 0; i < edges.size(); ++i) {
        e64[i] = as<f64>(edges[i]);
    }
    Array<f64> fb64(num_bands * h, scratch.allocator());
    KEEL_TRY(slaney_mel_filterbank(as<f64>(sample_rate), fft_len, e64.as_ref(),
                                   MutMatRef<f64>(fb64.as_mut_ref(), num_bands, h)));
    f32* dst = fb.data();
    for (usize i = 0; i < fb64.size(); ++i) {
        dst[i] = as<f32>(fb64[i]);
    }
    return Error::ok();
}

Error gammatone_filterbank(f32 sample_rate, ArrayRef<f32> center_freqs_hz, usize fft_len,
                           MutMatRef<f32> fb) noexcept {
    return gammatone_filterbank(sample_rate, center_freqs_hz, fft_len, true, fb);
}

Error gammatone_filterbank(f32 sample_rate, ArrayRef<f32> center_freqs_hz, usize fft_len,
                           bool bandwidth_normalize, MutMatRef<f32> fb) noexcept {
    if (!(sample_rate > 0.0f) || !keel::is_finite(sample_rate) || fft_len == 0) {
        return ErrorCode::InvalidArgument;
    }
    const usize num_bands = center_freqs_hz.size();
    if (num_bands == 0) {
        return Error::ok();
    }
    const usize h = fft_len / 2 + 1;
    if (fb.rows() != num_bands || fb.cols() != h) {
        return ErrorCode::InvalidArgument;
    }
    ArenaTemp scratch = keel::get_scratch();
    Array<f64> cf64(num_bands, scratch.allocator());
    for (usize i = 0; i < num_bands; ++i) {
        cf64[i] = as<f64>(center_freqs_hz[i]);
    }
    Array<f64> fb64(num_bands * h, scratch.allocator());
    KEEL_TRY(gammatone_filterbank(as<f64>(sample_rate), cf64.as_ref(), fft_len, bandwidth_normalize,
                                  MutMatRef<f64>(fb64.as_mut_ref(), num_bands, h)));
    f32* dst = fb.data();
    for (usize i = 0; i < fb64.size(); ++i) {
        dst[i] = as<f32>(fb64[i]);
    }
    return Error::ok();
}

Error mfcc(ArrayRef<f32> x, f32 sample_rate, usize num_coeffs, MutMatRef<f32> coeffs,
           MutMatRef<f32> delta, MutMatRef<f32> delta_delta, Allocator* alloc) {
    if (!(sample_rate > 0.0f) || !keel::is_finite(sample_rate) || num_coeffs <= 1 ||
        num_coeffs == Limits<usize>::kMax) {
        return ErrorCode::InvalidArgument;
    }
    const FrameGeometry fg = compute_frame_geometry(x.size(), as<f64>(sample_rate), 0.03, 0.02);
    if (fg.num_frames == 0 || fg.win_len == 0) {
        return Error::ok();
    }
    const usize num_cols = num_coeffs + 1;
    if (mul_overflows(fg.num_frames, num_cols)) {
        return ErrorCode::Overflow;
    }
    if (coeffs.rows() != fg.num_frames || coeffs.cols() != num_cols) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta.empty() && (delta.rows() != fg.num_frames || delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta.empty() &&
        (delta_delta.rows() != fg.num_frames || delta_delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }

    const usize total = fg.num_frames * num_cols;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> x64(x.size(), scratch.allocator());
    for (usize i = 0; i < x.size(); ++i) {
        x64[i] = as<f64>(x[i]);
    }
    Array<f64> c64_buf(total, scratch.allocator());
    Array<f64> d64_buf(delta.empty() ? 0u : total, scratch.allocator());
    Array<f64> dd64_buf(delta_delta.empty() ? 0u : total, scratch.allocator());

    MutMatRef<f64> d_view =
        delta.empty() ? MutMatRef<f64>{} : MutMatRef<f64>(d64_buf.as_mut_ref(), fg.num_frames, num_cols);
    MutMatRef<f64> dd_view = delta_delta.empty()
                                 ? MutMatRef<f64>{}
                                 : MutMatRef<f64>(dd64_buf.as_mut_ref(), fg.num_frames, num_cols);

    KEEL_TRY(mfcc(x64.as_ref(), as<f64>(sample_rate), num_coeffs,
                  MutMatRef<f64>(c64_buf.as_mut_ref(), fg.num_frames, num_cols), d_view, dd_view,
                  scratch.allocator()));
    f32* cp = coeffs.data();
    for (usize i = 0; i < total; ++i) {
        cp[i] = as<f32>(c64_buf[i]);
    }
    if (!delta.empty()) {
        f32* dp = delta.data();
        for (usize i = 0; i < total; ++i) {
            dp[i] = as<f32>(d64_buf[i]);
        }
    }
    if (!delta_delta.empty()) {
        f32* ddp = delta_delta.data();
        for (usize i = 0; i < total; ++i) {
            ddp[i] = as<f32>(dd64_buf[i]);
        }
    }
    return Error::ok();
}

Error gtcc(ArrayRef<f32> x, f32 sample_rate, usize num_coeffs, MutMatRef<f32> coeffs,
           MutMatRef<f32> delta, MutMatRef<f32> delta_delta, Allocator* alloc) {
    if (!(sample_rate > 0.0f) || !keel::is_finite(sample_rate) || num_coeffs <= 1 ||
        num_coeffs == Limits<usize>::kMax) {
        return ErrorCode::InvalidArgument;
    }
    const FrameGeometry fg = compute_frame_geometry(x.size(), as<f64>(sample_rate), 0.03, 0.02);
    if (fg.num_frames == 0 || fg.win_len == 0) {
        return Error::ok();
    }
    const usize num_cols = num_coeffs + 1;
    if (mul_overflows(fg.num_frames, num_cols)) {
        return ErrorCode::Overflow;
    }
    if (coeffs.rows() != fg.num_frames || coeffs.cols() != num_cols) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta.empty() && (delta.rows() != fg.num_frames || delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta.empty() &&
        (delta_delta.rows() != fg.num_frames || delta_delta.cols() != num_cols)) {
        return ErrorCode::InvalidArgument;
    }

    const usize total = fg.num_frames * num_cols;
    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> x64(x.size(), scratch.allocator());
    for (usize i = 0; i < x.size(); ++i) {
        x64[i] = as<f64>(x[i]);
    }
    Array<f64> c64_buf(total, scratch.allocator());
    Array<f64> d64_buf(delta.empty() ? 0u : total, scratch.allocator());
    Array<f64> dd64_buf(delta_delta.empty() ? 0u : total, scratch.allocator());

    MutMatRef<f64> d_view =
        delta.empty() ? MutMatRef<f64>{} : MutMatRef<f64>(d64_buf.as_mut_ref(), fg.num_frames, num_cols);
    MutMatRef<f64> dd_view = delta_delta.empty()
                                 ? MutMatRef<f64>{}
                                 : MutMatRef<f64>(dd64_buf.as_mut_ref(), fg.num_frames, num_cols);

    KEEL_TRY(gtcc(x64.as_ref(), as<f64>(sample_rate), num_coeffs,
                  MutMatRef<f64>(c64_buf.as_mut_ref(), fg.num_frames, num_cols), d_view, dd_view,
                  scratch.allocator()));
    f32* cp = coeffs.data();
    for (usize i = 0; i < total; ++i) {
        cp[i] = as<f32>(c64_buf[i]);
    }
    if (!delta.empty()) {
        f32* dp = delta.data();
        for (usize i = 0; i < total; ++i) {
            dp[i] = as<f32>(d64_buf[i]);
        }
    }
    if (!delta_delta.empty()) {
        f32* ddp = delta_delta.data();
        for (usize i = 0; i < total; ++i) {
            ddp[i] = as<f32>(dd64_buf[i]);
        }
    }
    return Error::ok();
}

Error mfcc_batch(MatRef<f64> x, f64 sample_rate, const CepstralPipeOptions& opts,
                 MutVolRef<f64> coeffs_out, MutVolRef<f64> delta_out,
                 MutVolRef<f64> delta_delta_out, MutArrayRef<f64> loc_out, Allocator* alloc) {
    ResolvedCepstralGeom g{};
    KEEL_TRY(resolve_cepstral_geom(x.rows(), sample_rate, opts, g));
    const usize num_chan = x.cols();
    if (!loc_out.empty() && loc_out.size() < g.num_frames) {
        return ErrorCode::InvalidArgument;
    }
    for (usize f = 0u; f < g.num_frames && !loc_out.empty(); ++f) {
        loc_out[f] = as<f64>(g.win_len + f * g.hop);
    }
    if (g.num_frames == 0u || num_chan == 0u) {
        return Error::ok();
    }
    if (coeffs_out.extent(0) != g.num_frames || coeffs_out.extent(1) != g.num_cols ||
        coeffs_out.extent(2) != num_chan) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_out.empty() &&
        (delta_out.extent(0) != g.num_frames || delta_out.extent(1) != g.num_cols ||
         delta_out.extent(2) != num_chan)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta_out.empty() &&
        (delta_delta_out.extent(0) != g.num_frames || delta_delta_out.extent(1) != g.num_cols ||
         delta_delta_out.extent(2) != num_chan)) {
        return ErrorCode::InvalidArgument;
    }

    constexpr usize kNumEdges = 42u;
    constexpr usize kNumBands = kNumEdges - 2u;
    const usize h = g.fft_len / 2u + 1u;
    ArenaTemp scratch = keel::get_scratch(alloc);

    Array<f64> win(g.win_len, scratch.allocator());
    if (g.use_default_win) {
        hamming_periodic(win.as_mut_ref());
    } else {
        for (usize i = 0u; i < g.win_len; ++i) {
            win[i] = opts.window[i];
        }
    }

    Array<f64> edges(kNumEdges, scratch.allocator());
    KEEL_TRY(slaney_mel_band_edges(edges.as_mut_ref()));
    Array<f64> fb(kNumBands * h, scratch.allocator());
    KEEL_TRY(slaney_mel_filterbank(sample_rate, g.fft_len, edges.as_ref(),
                                   MutMatRef<f64>(fb.as_mut_ref(), kNumBands, h)));
    KEEL_TRY_ASSIGN(fft::FftPlan1D plan, fft::FftPlan1D::create(g.fft_len, scratch.allocator()));

    Array<f64> frame(g.fft_len, 0.0, scratch.allocator());
    Array<c64> half_spec(h, scratch.allocator());
    Array<f64> mag(h, scratch.allocator());
    Array<f64> mel_mag(kNumBands * g.num_frames, 0.0, scratch.allocator());
    Array<f64> log_e(g.num_frames, scratch.allocator());
    Array<f64> cep(g.num_frames * opts.num_coeffs, scratch.allocator());

    const usize num_samples = x.rows();
    const usize page_stride = g.num_frames * g.num_cols;
    for (usize ch = 0u; ch < num_chan; ++ch) {
        const f64* x_ch = x.data() + ch * num_samples;
        for (usize f = 0u; f < g.num_frames; ++f) {
            const usize start = f * g.hop;
            log_e[f] = safe_log_frame_energy(x_ch + start, g.win_len);
            for (usize i = 0u; i < g.win_len; ++i) {
                frame[i] = x_ch[start + i] * win[i];
            }
            for (usize i = g.win_len; i < g.fft_len; ++i) {
                frame[i] = 0.0;
            }
            KEEL_TRY(plan.exec_rfft(frame.as_ref(), half_spec.as_mut_ref()));
            for (usize j = 0u; j < h; ++j) {
                mag[j] = keel::abs(half_spec[j]);
            }
            f64* mel_col = mel_mag.data() + f * kNumBands;
            for (usize b = 0u; b < kNumBands; ++b) {
                mel_col[b] = 0.0;
            }
            for (usize j = 0u; j < h; ++j) {
                const f64 mj = mag[j];
                const f64* fb_col = fb.data() + j * kNumBands;
                for (usize b = 0u; b < kNumBands; ++b) {
                    mel_col[b] += fb_col[b] * mj;
                }
            }
        }
        KEEL_TRY(cepstral_coefficients(
            MatRef<f64>(mel_mag.as_ref(), kNumBands, g.num_frames),
            opts.num_coeffs, opts.rectification,
            MutMatRef<f64>(cep.as_mut_ref(), g.num_frames, opts.num_coeffs),
            scratch.allocator()));

        f64* c_ch = coeffs_out.data() + ch * page_stride;
        f64* d_ch = delta_out.empty() ? nullptr : (delta_out.data() + ch * page_stride);
        f64* dd_ch = delta_delta_out.empty() ? nullptr : (delta_delta_out.data() + ch * page_stride);
        KEEL_TRY(assemble_cepstral_and_deltas(
            g.num_frames, opts.num_coeffs, g.num_cols, opts, cep.data(),
            log_e.data(), c_ch, d_ch, dd_ch, scratch.allocator()));
    }
    return Error::ok();
}

Error gtcc_batch(MatRef<f64> x, f64 sample_rate, const CepstralPipeOptions& opts,
                 MutVolRef<f64> coeffs_out, MutVolRef<f64> delta_out,
                 MutVolRef<f64> delta_delta_out, MutArrayRef<f64> loc_out, Allocator* alloc) {
    ResolvedCepstralGeom g{};
    KEEL_TRY(resolve_cepstral_geom(x.rows(), sample_rate, opts, g));
    const f64 f_low = opts.freq_lo;
    const f64 f_high = (opts.freq_hi < 0.0) ? (sample_rate * 0.5) : opts.freq_hi;
    if (!keel::is_finite(f_low) || !keel::is_finite(f_high) || !(f_low > 0.0) ||
        !(f_low < f_high) || f_high > sample_rate * 0.5 + 1e-9) {
        return ErrorCode::InvalidArgument;
    }
    const f64 low_erb = hz_to_erb(f_low);
    const f64 high_erb = hz_to_erb(f_high);
    const f64 diff_erb = keel::ceil(high_erb - low_erb);
    const usize num_bands = (diff_erb > 0.0) ? as<usize>(diff_erb) : 0u;
    const usize num_chan = x.cols();

    if (!loc_out.empty() && loc_out.size() < g.num_frames) {
        return ErrorCode::InvalidArgument;
    }
    for (usize f = 0u; f < g.num_frames && !loc_out.empty(); ++f) {
        loc_out[f] = as<f64>(g.win_len + f * g.hop);
    }
    if (g.num_frames == 0u || num_chan == 0u || num_bands == 0u) {
        return Error::ok();
    }
    if (coeffs_out.extent(0) != g.num_frames || coeffs_out.extent(1) != g.num_cols ||
        coeffs_out.extent(2) != num_chan) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_out.empty() &&
        (delta_out.extent(0) != g.num_frames || delta_out.extent(1) != g.num_cols ||
         delta_out.extent(2) != num_chan)) {
        return ErrorCode::InvalidArgument;
    }
    if (!delta_delta_out.empty() &&
        (delta_delta_out.extent(0) != g.num_frames || delta_delta_out.extent(1) != g.num_cols ||
         delta_delta_out.extent(2) != num_chan)) {
        return ErrorCode::InvalidArgument;
    }

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> win(g.win_len, scratch.allocator());
    if (g.use_default_win) {
        hamming_periodic(win.as_mut_ref());
    } else {
        for (usize i = 0u; i < g.win_len; ++i) {
            win[i] = opts.window[i];
        }
    }

    Array<f64> fc(num_bands, scratch.allocator());
    if (num_bands == 1u) {
        fc[0] = erb_to_hz(low_erb);
    } else {
        const f64 step = (high_erb - low_erb) / as<f64>(num_bands - 1u);
        for (usize i = 0u; i < num_bands; ++i) {
            fc[i] = erb_to_hz(low_erb + step * as<f64>(i));
        }
    }

    const usize h = g.fft_len / 2u + 1u;
    const bool nyquist_single = ((g.fft_len & 1u) == 0u);
    const usize num_samples = x.rows();
    const usize page_stride = g.num_frames * g.num_cols;

    Array<f64> bank(opts.filter_domain == GtccFilterDomain::Frequency ? (num_bands * h) : 0u,
                    0.0, scratch.allocator());
    if (opts.filter_domain == GtccFilterDomain::Frequency) {
        KEEL_TRY(gammatone_filterbank(sample_rate, fc.as_ref(), g.fft_len, true,
                                      MutMatRef<f64>(bank.as_mut_ref(), num_bands, h)));
    }
    KEEL_TRY_ASSIGN(fft::FftPlan1D plan, fft::FftPlan1D::create(g.fft_len, scratch.allocator()));

    Array<f64> frame(g.fft_len, 0.0, scratch.allocator());
    Array<c64> half_spec(h, scratch.allocator());
    Array<f64> mag(h, scratch.allocator());
    Array<f64> band_energy(num_bands * g.num_frames, 0.0, scratch.allocator());
    Array<f64> log_e(g.num_frames, scratch.allocator());
    Array<f64> cep(g.num_frames * opts.num_coeffs, scratch.allocator());
    Array<f64> y_tmp1(opts.filter_domain == GtccFilterDomain::Time ? num_samples : 0u,
                      0.0, scratch.allocator());
    Array<f64> y_tmp2(opts.filter_domain == GtccFilterDomain::Time ? num_samples : 0u,
                      0.0, scratch.allocator());

    for (usize ch = 0u; ch < num_chan; ++ch) {
        const f64* x_ch = x.data() + ch * num_samples;
        for (usize f = 0u; f < g.num_frames; ++f) {
            log_e[f] = safe_log_frame_energy(x_ch + f * g.hop, g.win_len);
        }

        if (opts.filter_domain == GtccFilterDomain::Frequency) {
            for (usize f = 0u; f < g.num_frames; ++f) {
                const usize start = f * g.hop;
                for (usize i = 0u; i < g.win_len; ++i) {
                    frame[i] = x_ch[start + i] * win[i];
                }
                for (usize i = g.win_len; i < g.fft_len; ++i) {
                    frame[i] = 0.0;
                }
                KEEL_TRY(plan.exec_rfft(frame.as_ref(), half_spec.as_mut_ref()));
                for (usize j = 0u; j < h; ++j) {
                    mag[j] = keel::abs(half_spec[j]);
                }
                f64* bm_col = band_energy.data() + f * num_bands;
                const f64 m0 = mag[0];
                for (usize b = 0u; b < num_bands; ++b) {
                    bm_col[b] = bank[b] * m0;
                }
                for (usize k = 1u; k + 1u < h; ++k) {
                    const f64 mk = 2.0 * mag[k];
                    const f64* bank_col = bank.data() + k * num_bands;
                    for (usize b = 0u; b < num_bands; ++b) {
                        bm_col[b] += bank_col[b] * mk;
                    }
                }
                if (h > 1u) {
                    const f64 m_last = nyquist_single ? mag[h - 1u] : (2.0 * mag[h - 1u]);
                    const f64* bank_col = bank.data() + (h - 1u) * num_bands;
                    for (usize b = 0u; b < num_bands; ++b) {
                        bm_col[b] += bank_col[b] * m_last;
                    }
                }
            }
        } else {
            for (usize b = 0u; b < num_bands; ++b) {
                const GammatoneStageCoeffs gc = compute_gammatone_stage_coeffs(fc[b], sample_rate);
                if (!(gc.gain > 0.0) || !keel::is_finite(gc.gain)) {
                    for (usize f = 0u; f < g.num_frames; ++f) {
                        band_energy[b + f * num_bands] = 0.0;
                    }
                    continue;
                }
                filter_biquad_1num_df2t(x_ch, y_tmp1.data(), num_samples,
                                        gc.a0 / gc.gain, gc.a11 / gc.gain, gc.b1, gc.b2);
                filter_biquad_1num_df2t(y_tmp1.data(), y_tmp2.data(), num_samples,
                                        gc.a0, gc.a12, gc.b1, gc.b2);
                filter_biquad_1num_df2t(y_tmp2.data(), y_tmp1.data(), num_samples,
                                        gc.a0, gc.a13, gc.b1, gc.b2);
                filter_biquad_1num_df2t(y_tmp1.data(), y_tmp2.data(), num_samples,
                                        gc.a0, gc.a14, gc.b1, gc.b2);
                for (usize f = 0u; f < g.num_frames; ++f) {
                    const usize start = f * g.hop;
                    f64 acc = 0.0;
                    for (usize i = 0u; i < g.win_len; ++i) {
                        acc += keel::abs(y_tmp2[start + i] * win[i]);
                    }
                    band_energy[b + f * num_bands] = acc;
                }
            }
        }

        KEEL_TRY(cepstral_coefficients(
            MatRef<f64>(band_energy.as_ref(), num_bands, g.num_frames),
            opts.num_coeffs, opts.rectification,
            MutMatRef<f64>(cep.as_mut_ref(), g.num_frames, opts.num_coeffs),
            scratch.allocator()));

        f64* c_ch = coeffs_out.data() + ch * page_stride;
        f64* d_ch = delta_out.empty() ? nullptr : (delta_out.data() + ch * page_stride);
        f64* dd_ch = delta_delta_out.empty() ? nullptr : (delta_delta_out.data() + ch * page_stride);
        KEEL_TRY(assemble_cepstral_and_deltas(
            g.num_frames, opts.num_coeffs, g.num_cols, opts, cep.data(),
            log_e.data(), c_ch, d_ch, dd_ch, scratch.allocator()));
    }
    return Error::ok();
}

} // namespace stem::audio
