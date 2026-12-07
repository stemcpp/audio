#include "stem/audio.h"

#include "keel/arena.h"
#include "keel/array.h"
#include "keel/complex.h"
#include "keel/fft.h"
#include "keel/math.h"

using namespace keel;

namespace stem::audio {

namespace {

struct ScaleScan {
    f64 max_abs = 0.0;
    bool has_nan = false;
    bool has_inf = false;
};

[[nodiscard]] ScaleScan scan_abs(ArrayRef<f64> v, usize m) noexcept {
    ScaleScan res{};
    for (usize i = 0; i < m; ++i) {
        const f64 x = v[i];
        if (keel::is_nan(x)) {
            res.has_nan = true;
            return res;
        }
        const f64 ax = keel::abs(x);
        if (keel::is_inf(ax)) {
            res.has_inf = true;
        }
        if (ax > res.max_abs) {
            res.max_abs = ax;
        }
    }
    return res;
}

} // namespace

Result<f64> spectral_centroid(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept {
    if (spectrum.empty() || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (keel::is_nan(freqs[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 sum_x = 0.0;
    f64 sum_fx = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 w = spectrum[i] * inv_s;
        sum_x += w;
        sum_fx += freqs[i] * w;
    }
    if (keel::is_nan(sum_x) || keel::is_nan(sum_fx)) {
        return ErrorCode::InvalidArgument;
    }
    return (sum_x > 0.0) ? (sum_fx / sum_x) : 0.0;
}

Result<f64> spectral_spread(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept {
    if (spectrum.empty() || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (keel::is_nan(freqs[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 sum_x = 0.0;
    f64 sum_fx = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 w = spectrum[i] * inv_s;
        sum_x += w;
        sum_fx += freqs[i] * w;
    }
    if (!(sum_x > 0.0)) {
        if (keel::is_nan(sum_x)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 c = sum_fx / sum_x;
    if (!keel::is_finite(c)) {
        return ErrorCode::InvalidArgument;
    }

    f64 max_df = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 adf = keel::abs(freqs[i] - c);
        if (adf > max_df) {
            max_df = adf;
        }
    }
    if (max_df == 0.0) {
        return 0.0;
    }
    if (!keel::is_finite(max_df)) {
        if (keel::is_nan(max_df)) {
            return ErrorCode::InvalidArgument;
        }
        return kInf;
    }

    const f64 inv_df = 1.0 / max_df;
    f64 sum_dx = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 z = (freqs[i] - c) * inv_df;
        sum_dx += (z * z) * (spectrum[i] * inv_s);
    }
    const f64 var = sum_dx / sum_x;
    if (!(var > 0.0)) {
        if (keel::is_nan(var)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    return max_df * keel::sqrt(var);
}

Result<f64> spectral_skewness(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept {
    if (spectrum.size() < 2 || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (keel::is_nan(freqs[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 sum_x = 0.0;
    f64 sum_fx = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 w = spectrum[i] * inv_s;
        sum_x += w;
        sum_fx += freqs[i] * w;
    }
    if (!(sum_x > 0.0)) {
        if (keel::is_nan(sum_x)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 centroid = sum_fx / sum_x;
    if (!keel::is_finite(centroid)) {
        return ErrorCode::InvalidArgument;
    }

    f64 max_df = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 adf = keel::abs(freqs[i] - centroid);
        if (adf > max_df) {
            max_df = adf;
        }
    }
    if (!(max_df > 0.0) || !keel::is_finite(max_df)) {
        if (keel::is_nan(max_df)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }

    const f64 inv_df = 1.0 / max_df;
    f64 m2 = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 z = (freqs[i] - centroid) * inv_df;
        m2 += (z * z) * (spectrum[i] * inv_s);
    }
    const f64 spread2_scaled = m2 / sum_x;
    if (!(spread2_scaled > 0.0)) {
        if (keel::is_nan(spread2_scaled)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 inv_spread = inv_df / keel::sqrt(spread2_scaled);

    f64 m3 = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 u = (freqs[i] - centroid) * inv_spread;
        m3 += (u * u * u) * (spectrum[i] * inv_s);
    }
    const f64 res = m3 / sum_x;
    if (keel::is_nan(res)) {
        return ErrorCode::InvalidArgument;
    }
    return res;
}

Result<f64> spectral_kurtosis(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept {
    if (spectrum.size() < 2 || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (keel::is_nan(freqs[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 sum_x = 0.0;
    f64 sum_fx = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 w = spectrum[i] * inv_s;
        sum_x += w;
        sum_fx += freqs[i] * w;
    }
    if (!(sum_x > 0.0)) {
        if (keel::is_nan(sum_x)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 centroid = sum_fx / sum_x;
    if (!keel::is_finite(centroid)) {
        return ErrorCode::InvalidArgument;
    }

    f64 max_df = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 adf = keel::abs(freqs[i] - centroid);
        if (adf > max_df) {
            max_df = adf;
        }
    }
    if (!(max_df > 0.0) || !keel::is_finite(max_df)) {
        if (keel::is_nan(max_df)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }

    const f64 inv_df = 1.0 / max_df;
    f64 m2 = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 z = (freqs[i] - centroid) * inv_df;
        m2 += (z * z) * (spectrum[i] * inv_s);
    }
    const f64 spread2_scaled = m2 / sum_x;
    if (!(spread2_scaled > 0.0)) {
        if (keel::is_nan(spread2_scaled)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 inv_spread = inv_df / keel::sqrt(spread2_scaled);

    f64 m4 = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 u = (freqs[i] - centroid) * inv_spread;
        const f64 u2 = u * u;
        m4 += (u2 * u2) * (spectrum[i] * inv_s);
    }
    const f64 res = m4 / sum_x;
    if (keel::is_nan(res)) {
        return ErrorCode::InvalidArgument;
    }
    return res;
}

Result<f64> spectral_rolloff_point(ArrayRef<f64> spectrum, ArrayRef<f64> freqs,
                                   f64 percentile) noexcept {
    if (spectrum.empty() || spectrum.size() != freqs.size() || !keel::is_finite(percentile) ||
        percentile < 0.0 || percentile > 1.0) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (keel::is_nan(freqs[i])) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 total = 0.0;
    for (usize i = 0; i < m; ++i) {
        total += spectrum[i] * inv_s;
    }
    if (!(total > 0.0)) {
        if (keel::is_nan(total)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    const f64 thresh = percentile * total;
    f64 accum = 0.0;
    for (usize i = 0; i < m; ++i) {
        accum += spectrum[i] * inv_s;
        if (accum >= thresh) {
            return freqs[i];
        }
    }
    return freqs[m - 1];
}

Result<f64> spectral_decrease(ArrayRef<f64> spectrum) noexcept {
    const usize m = spectrum.size();
    if (m < 2) {
        return ErrorCode::InvalidArgument;
    }
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    const f64 x0 = spectrum[0] * inv_s;
    f64 num = 0.0;
    f64 den = 0.0;
    for (usize k = 1; k < m; ++k) {
        const f64 xk = spectrum[k] * inv_s;
        num += (xk - x0) / as<f64>(k);
        den += xk;
    }
    if (keel::is_nan(num) || keel::is_nan(den)) {
        return ErrorCode::InvalidArgument;
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

Result<f64> spectral_slope(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept {
    if (spectrum.size() < 2 || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = spectrum.size();
    const ScaleScan ss = scan_abs(spectrum, m);
    const ScaleScan fs = scan_abs(freqs, m);
    if (ss.has_nan || fs.has_nan || ss.has_inf || fs.has_inf) {
        return ErrorCode::InvalidArgument;
    }
    if (ss.max_abs == 0.0 || fs.max_abs == 0.0) {
        return 0.0;
    }

    const f64 inv_s = 1.0 / ss.max_abs;
    const f64 inv_f = 1.0 / fs.max_abs;
    f64 mean_f = 0.0;
    f64 mean_x = 0.0;
    for (usize i = 0; i < m; ++i) {
        mean_f += freqs[i] * inv_f;
        mean_x += spectrum[i] * inv_s;
    }
    const f64 mf = as<f64>(m);
    mean_f /= mf;
    mean_x /= mf;

    f64 num = 0.0;
    f64 den = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 df = freqs[i] * inv_f - mean_f;
        const f64 dx = spectrum[i] * inv_s - mean_x;
        num += df * dx;
        den += df * df;
    }
    if (!(den > 0.0)) {
        return 0.0;
    }
    const f64 res = (num / den) * (ss.max_abs / fs.max_abs);
    if (keel::is_nan(res)) {
        return ErrorCode::InvalidArgument;
    }
    return res;
}

Result<f64> spectral_crest(ArrayRef<f64> spectrum) noexcept {
    const usize m = spectrum.size();
    if (m == 0) {
        return ErrorCode::InvalidArgument;
    }
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 mx = spectrum[0] * inv_s;
    f64 sm = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 v = spectrum[i] * inv_s;
        if (v > mx) {
            mx = v;
        }
        sm += v;
    }
    const f64 mean = sm / as<f64>(m);
    if (keel::is_nan(mean) || keel::is_nan(mx)) {
        return ErrorCode::InvalidArgument;
    }
    return (mean > 0.0) ? (mx / mean) : 0.0;
}

Result<f64> spectral_entropy(ArrayRef<f64> spectrum) noexcept {
    const usize m = spectrum.size();
    if (m < 2) {
        return ErrorCode::InvalidArgument;
    }
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    const f64 inv_s = ss.has_inf ? 1.0 : (1.0 / ss.max_abs);
    f64 sm = 0.0;
    for (usize i = 0; i < m; ++i) {
        sm += spectrum[i] * inv_s;
    }
    if (!(sm > 0.0)) {
        if (keel::is_nan(sm)) {
            return ErrorCode::InvalidArgument;
        }
        return 0.0;
    }
    f64 h = 0.0;
    for (usize i = 0; i < m; ++i) {
        const f64 q = (spectrum[i] * inv_s) / sm;
        if (q > 0.0) {
            h -= q * keel::log(q);
        }
    }
    const f64 res = h / keel::log(as<f64>(m));
    if (keel::is_nan(res)) {
        return ErrorCode::InvalidArgument;
    }
    return res;
}

Result<f64> spectral_flatness(ArrayRef<f64> spectrum) noexcept {
    const usize m = spectrum.size();
    if (m == 0) {
        return ErrorCode::InvalidArgument;
    }
    const ScaleScan ss = scan_abs(spectrum, m);
    if (ss.has_nan) {
        return ErrorCode::InvalidArgument;
    }
    for (usize i = 0; i < m; ++i) {
        if (spectrum[i] < 0.0) {
            return ErrorCode::InvalidArgument;
        }
    }
    if (ss.max_abs == 0.0) {
        return 0.0;
    }
    constexpr f64 kEps = Limits<f64>::kEpsilon;
    const f64 mf = as<f64>(m);
    if (!ss.has_inf && ss.max_abs > 1e150) {
        const f64 inv_s = 1.0 / ss.max_abs;
        const f64 eps_scaled = kEps * inv_s;
        f64 sum_log = 0.0;
        f64 sum_x = 0.0;
        for (usize i = 0; i < m; ++i) {
            const f64 v = spectrum[i] * inv_s;
            sum_log += keel::log(v + eps_scaled);
            sum_x += v;
        }
        const f64 geom = keel::exp(sum_log / mf);
        const f64 arith = sum_x / mf;
        return (arith > 0.0) ? (geom / arith) : 0.0;
    }

    f64 sum_log = 0.0;
    f64 sum_x = 0.0;
    for (usize i = 0; i < m; ++i) {
        sum_log += keel::log(spectrum[i] + kEps);
        sum_x += spectrum[i];
    }
    const f64 geom = keel::exp(sum_log / mf);
    const f64 arith = sum_x / mf;
    const f64 res = (arith > 0.0) ? (geom / arith) : 0.0;
    if (keel::is_nan(res)) {
        return ErrorCode::InvalidArgument;
    }
    return res;
}

Result<f64> spectral_flux(ArrayRef<f64> current, ArrayRef<f64> previous, f64 norm_p) noexcept {
    if (current.empty() || current.size() != previous.size() || keel::is_nan(norm_p) ||
        !(norm_p > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = current.size();
    f64 max_d = 0.0;
    bool has_inf = false;
    for (usize i = 0; i < m; ++i) {
        const f64 d = keel::abs(current[i] - previous[i]);
        if (keel::is_nan(d)) {
            return ErrorCode::InvalidArgument;
        }
        if (keel::is_inf(d)) {
            has_inf = true;
        }
        if (d > max_d) {
            max_d = d;
        }
    }
    if (has_inf) {
        return kInf;
    }
    if (max_d == 0.0) {
        return 0.0;
    }
    if (keel::is_inf(norm_p)) {
        return max_d;
    }

    const f64 inv_d = 1.0 / max_d;
    f64 s = 0.0;
    if (norm_p == 1.0) {
        for (usize i = 0; i < m; ++i) {
            s += keel::abs(current[i] - previous[i]) * inv_d;
        }
        return max_d * s;
    }
    if (norm_p == 2.0) {
        for (usize i = 0; i < m; ++i) {
            const f64 r = keel::abs(current[i] - previous[i]) * inv_d;
            s += r * r;
        }
        return max_d * keel::sqrt(s);
    }
    for (usize i = 0; i < m; ++i) {
        const f64 r = keel::abs(current[i] - previous[i]) * inv_d;
        s += keel::pow(r, norm_p);
    }
    return max_d * keel::pow(s, 1.0 / norm_p);
}

Result<f64> spectral_flux(ArrayRef<c64> current, ArrayRef<c64> previous, f64 norm_p) noexcept {
    if (current.empty() || current.size() != previous.size() || keel::is_nan(norm_p) ||
        !(norm_p > 0.0)) {
        return ErrorCode::InvalidArgument;
    }
    const usize m = current.size();
    f64 max_d = 0.0;
    bool has_inf = false;
    for (usize i = 0; i < m; ++i) {
        const c64 diff = current[i] - previous[i];
        if (keel::is_nan(diff.real()) || keel::is_nan(diff.imag())) {
            return ErrorCode::InvalidArgument;
        }
        const f64 d = keel::abs(diff);
        if (keel::is_inf(d)) {
            has_inf = true;
        }
        if (d > max_d) {
            max_d = d;
        }
    }
    if (has_inf) {
        return kInf;
    }
    if (max_d == 0.0) {
        return 0.0;
    }
    if (keel::is_inf(norm_p)) {
        return max_d;
    }

    const f64 inv_d = 1.0 / max_d;
    f64 s = 0.0;
    if (norm_p == 1.0) {
        for (usize i = 0; i < m; ++i) {
            s += keel::abs(current[i] - previous[i]) * inv_d;
        }
        return max_d * s;
    }
    if (norm_p == 2.0) {
        for (usize i = 0; i < m; ++i) {
            const f64 r = keel::abs(current[i] - previous[i]) * inv_d;
            s += r * r;
        }
        return max_d * keel::sqrt(s);
    }
    for (usize i = 0; i < m; ++i) {
        const f64 r = keel::abs(current[i] - previous[i]) * inv_d;
        s += keel::pow(r, norm_p);
    }
    return max_d * keel::pow(s, 1.0 / norm_p);
}

namespace {

template <typename Fn>
Result<f32> lift_spec_freq_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs, Fn fn) noexcept {
    if (spectrum.empty() || spectrum.size() != freqs.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = spectrum.size();
    ArenaTemp scratch = keel::get_scratch();
    Array<f64> sp64(n, scratch.allocator());
    Array<f64> fr64(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        sp64[i] = as<f64>(spectrum[i]);
        fr64[i] = as<f64>(freqs[i]);
    }
    KEEL_TRY_ASSIGN(const f64 r, fn(sp64.as_ref(), fr64.as_ref()));
    return as<f32>(r);
}

template <typename Fn>
Result<f32> lift_spec_only_f32(ArrayRef<f32> spectrum, Fn fn) noexcept {
    if (spectrum.empty()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = spectrum.size();
    ArenaTemp scratch = keel::get_scratch();
    Array<f64> sp64(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        sp64[i] = as<f64>(spectrum[i]);
    }
    KEEL_TRY_ASSIGN(const f64 r, fn(sp64.as_ref()));
    return as<f32>(r);
}

} // namespace

namespace detail {

Result<f32> spectral_centroid_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_centroid(s, f);
                              });
}

Result<f32> spectral_spread_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_spread(s, f);
                              });
}

Result<f32> spectral_skewness_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_skewness(s, f);
                              });
}

Result<f32> spectral_kurtosis_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_kurtosis(s, f);
                              });
}

Result<f32> spectral_rolloff_point_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs,
                                       f32 percentile) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [percentile](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_rolloff_point(s, f, as<f64>(percentile));
                              });
}

Result<f32> spectral_decrease_f32(ArrayRef<f32> spectrum) noexcept {
    return lift_spec_only_f32(spectrum,
                              [](ArrayRef<f64> s) noexcept { return spectral_decrease(s); });
}

Result<f32> spectral_slope_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept {
    return lift_spec_freq_f32(spectrum, freqs,
                              [](ArrayRef<f64> s, ArrayRef<f64> f) noexcept {
                                  return spectral_slope(s, f);
                              });
}

Result<f32> spectral_crest_f32(ArrayRef<f32> spectrum) noexcept {
    return lift_spec_only_f32(spectrum, [](ArrayRef<f64> s) noexcept { return spectral_crest(s); });
}

Result<f32> spectral_entropy_f32(ArrayRef<f32> spectrum) noexcept {
    return lift_spec_only_f32(spectrum,
                              [](ArrayRef<f64> s) noexcept { return spectral_entropy(s); });
}

Result<f32> spectral_flatness_f32(ArrayRef<f32> spectrum) noexcept {
    return lift_spec_only_f32(spectrum,
                              [](ArrayRef<f64> s) noexcept { return spectral_flatness(s); });
}

Result<f32> spectral_flux_f32(ArrayRef<f32> current, ArrayRef<f32> previous, f32 norm_p) noexcept {
    return lift_spec_freq_f32(current, previous,
                              [norm_p](ArrayRef<f64> c, ArrayRef<f64> p) noexcept {
                                  return spectral_flux(c, p, as<f64>(norm_p));
                              });
}

Result<f32> spectral_flux_c32(ArrayRef<c32> current, ArrayRef<c32> previous, f32 norm_p) noexcept {
    if (current.empty() || current.size() != previous.size()) {
        return ErrorCode::InvalidArgument;
    }
    const usize n = current.size();
    ArenaTemp scratch = keel::get_scratch();
    Array<c64> c64_cur(n, scratch.allocator());
    Array<c64> c64_prv(n, scratch.allocator());
    for (usize i = 0; i < n; ++i) {
        c64_cur[i] = c64(as<f64>(current[i].re), as<f64>(current[i].im));
        c64_prv[i] = c64(as<f64>(previous[i].re), as<f64>(previous[i].im));
    }
    KEEL_TRY_ASSIGN(const f64 r, spectral_flux(c64_cur.as_ref(), c64_prv.as_ref(), as<f64>(norm_p)));
    return as<f32>(r);
}

} // namespace detail

Result<AudioDescriptorStftResult> descriptor_stft(MatRef<f64> x, f64 sample_rate,
                                                  ArrayRef<f64> window, usize overlap, usize nfft,
                                                  f64 range_lo, f64 range_hi, bool magnitude,
                                                  Allocator* alloc) {
    const usize x_len = x.rows();
    const usize num_chan = x.cols();
    const usize win_len = window.size();
    if (!(sample_rate > 0.0) || !keel::is_finite(sample_rate) || win_len == 0u ||
        overlap >= win_len || nfft < win_len || nfft < 2u || !(range_lo <= range_hi)) {
        return ErrorCode::InvalidArgument;
    }

    const usize hop = win_len - overlap;
    const usize num_frames = (x_len >= win_len) ? ((x_len - win_len) / hop + 1u) : 0u;
    const usize bin_low = as<usize>(keel::ceil(range_lo * as<f64>(nfft) / sample_rate + 1.0));
    const usize bin_high = as<usize>(keel::floor(range_hi * as<f64>(nfft) / sample_rate + 1.0));
    const usize m_bins = (bin_high >= bin_low && bin_low >= 1u) ? (bin_high - bin_low + 1u) : 0u;

    Array<f64> s_mat(m_bins * num_frames * num_chan, 0.0, alloc);
    Array<f64> f_vec(m_bins, 0.0, alloc);
    if (num_frames == 0u || m_bins == 0u || num_chan == 0u) {
        return AudioDescriptorStftResult{keel::move(s_mat), keel::move(f_vec), m_bins, num_frames,
                                         num_chan};
    }

    for (usize k = 0u; k < m_bins; ++k) {
        f_vec[k] = (sample_rate / as<f64>(nfft)) * as<f64>(bin_low - 1u + k);
    }
    if ((nfft % 2u) != 0u && bin_high == nfft / 2u + 1u) {
        f_vec[m_bins - 1u] = sample_rate * as<f64>(nfft - 1u) / (2.0 * as<f64>(nfft));
    }

    f64 win_sum = 0.0;
    for (usize i = 0u; i < win_len; ++i) win_sum += window[i];
    const f64 inv_pow = (win_sum != 0.0) ? (1.0 / (0.5 * win_sum * win_sum)) : 0.0;
    const f64 mag_scl = (win_sum != 0.0) ? (2.0 / win_sum) : 0.0;
    const bool halve_dc = (bin_low == 1u);
    const bool halve_nyq = (bin_high == nfft / 2u + 1u) && ((nfft % 2u) == 0u);

    ArenaTemp scratch = keel::get_scratch(alloc);
    Array<f64> padded_frame(nfft, 0.0, scratch.allocator());
    Array<c64> spec(nfft, c64(0.0, 0.0), scratch.allocator());
    const f64* x_ptr = x.data();
    f64* s_ptr = s_mat.data();

    for (usize c = 0u; c < num_chan; ++c) {
        for (usize f = 0u; f < num_frames; ++f) {
            const usize start = f * hop;
            for (usize i = 0u; i < win_len; ++i) {
                padded_frame[i] = x_ptr[c * x_len + start + i] * window[i];
            }
            for (usize i = win_len; i < nfft; ++i) {
                padded_frame[i] = 0.0;
            }
            KEEL_TRY(keel::fft::fft_1d_real(padded_frame.as_ref(), spec.as_mut_ref(),
                                            scratch.allocator()));
            f64* col = s_ptr + (c * num_frames + f) * m_bins;
            for (usize k = 0u; k < m_bins; ++k) {
                const f64 p = keel::norm(spec[bin_low - 1u + k]);
                col[k] = magnitude ? (mag_scl * keel::sqrt(p)) : (p * inv_pow);
            }
            if (halve_dc) col[0] *= 0.5;
            if (halve_nyq) col[m_bins - 1u] *= 0.5;
        }
    }
    return AudioDescriptorStftResult{keel::move(s_mat), keel::move(f_vec), m_bins, num_frames,
                                     num_chan};
}

namespace {

template <typename T>
Error spectral_flux_batch_impl(ArrayRef<T> x, usize num_bins, usize num_frames, usize num_channels,
                               f64 norm_p, ArrayRef<f64> init_cond, MutMatRef<f64> flux_out,
                               MutMatRef<f64> final_cond) noexcept {
    if (norm_p <= 0.0 || flux_out.rows() != num_frames || flux_out.cols() != num_channels) {
        return ErrorCode::InvalidArgument;
    }
    if (num_bins == 0u || num_frames == 0u || num_channels == 0u) {
        return Error::ok();
    }
    if (x.size() < num_bins * num_frames * num_channels) {
        return ErrorCode::InvalidArgument;
    }
    const bool have_ic = !init_cond.empty();
    if (have_ic && init_cond.size() != num_bins * num_channels) {
        return ErrorCode::InvalidArgument;
    }
    const bool have_fc = (final_cond.rows() != 0u || final_cond.cols() != 0u);
    if (have_fc && (final_cond.rows() != num_bins || final_cond.cols() != num_channels)) {
        return ErrorCode::InvalidArgument;
    }

    const f64 inv_p = 1.0 / norm_p;
    f64* out_ptr = flux_out.data();
    f64* fc_ptr = have_fc ? final_cond.data() : nullptr;

    auto read_mag = [&](usize idx) noexcept -> f64 {
        if constexpr (IsSame<T, c64>) {
            return keel::abs(x[idx]);
        } else {
            return x[idx];
        }
    };

    for (usize c = 0u; c < num_channels; ++c) {
        const usize first = (c * num_frames) * num_bins;
        f64 r0 = 0.0;
        if (have_ic) {
            f64 s = 0.0;
            for (usize i = 0u; i < num_bins; ++i) {
                const f64 diff = keel::abs(read_mag(first + i) - init_cond[c * num_bins + i]);
                s += (norm_p == 1.0) ? diff : ((norm_p == 2.0) ? (diff * diff) : keel::pow(diff, norm_p));
            }
            r0 = (norm_p == 1.0) ? s : ((norm_p == 2.0) ? keel::sqrt(s) : keel::pow(s, inv_p));
        }
        out_ptr[c * num_frames] = r0;
        for (usize fr = 1u; fr < num_frames; ++fr) {
            const usize cur_base = (c * num_frames + fr) * num_bins;
            const usize prv_base = (c * num_frames + fr - 1u) * num_bins;
            f64 s = 0.0;
            for (usize i = 0u; i < num_bins; ++i) {
                const f64 diff = keel::abs(x[cur_base + i] - x[prv_base + i]);
                s += (norm_p == 1.0) ? diff : ((norm_p == 2.0) ? (diff * diff) : keel::pow(diff, norm_p));
            }
            out_ptr[c * num_frames + fr] =
                (norm_p == 1.0) ? s : ((norm_p == 2.0) ? keel::sqrt(s) : keel::pow(s, inv_p));
        }
        if (have_fc) {
            const usize last = (c * num_frames + num_frames - 1u) * num_bins;
            for (usize i = 0u; i < num_bins; ++i) {
                fc_ptr[c * num_bins + i] = read_mag(last + i);
            }
        }
    }
    return Error::ok();
}

} // namespace

Error spectral_flux_batch(ArrayRef<f64> x, usize num_bins, usize num_frames, usize num_channels,
                          f64 norm_p, ArrayRef<f64> init_cond, MutMatRef<f64> flux_out,
                          MutMatRef<f64> final_cond) noexcept {
    return spectral_flux_batch_impl<f64>(x, num_bins, num_frames, num_channels, norm_p, init_cond,
                                         flux_out, final_cond);
}

Error spectral_flux_batch(ArrayRef<c64> x, usize num_bins, usize num_frames, usize num_channels,
                          f64 norm_p, ArrayRef<f64> init_cond, MutMatRef<f64> flux_out,
                          MutMatRef<f64> final_cond) noexcept {
    return spectral_flux_batch_impl<c64>(x, num_bins, num_frames, num_channels, norm_p, init_cond,
                                         flux_out, final_cond);
}

namespace {

template <typename OutT, typename EvalFn>
Error eval_descriptor_batch_impl(ArrayRef<f64> x, usize num_bins, usize num_frames,
                                 usize num_channels, MutMatRef<OutT> out,
                                 EvalFn&& eval_col) noexcept {
    if (out.rows() != num_frames || out.cols() != num_channels) {
        return ErrorCode::InvalidArgument;
    }
    if (num_frames == 0u || num_channels == 0u) {
        return Error::ok();
    }
    if (num_bins == 0u) {
        keel::fill_n(out.data(), num_frames * num_channels, as<OutT>(0));
        return Error::ok();
    }
    if (num_frames > Limits<usize>::kMax / num_channels) {
        return ErrorCode::Overflow;
    }
    const usize total_cols = num_frames * num_channels;
    if (num_bins > Limits<usize>::kMax / total_cols) {
        return ErrorCode::Overflow;
    }
    if (x.size() < num_bins * total_cols) {
        return ErrorCode::InvalidArgument;
    }
    OutT* out_ptr = out.data();
    const f64 nan_v = Limits<f64>::quiet_nan();
    for (usize col = 0u; col < total_cols; ++col) {
        const ArrayRef<f64> spec(x.data() + col * num_bins, num_bins);
        const Result<f64> r = eval_col(spec);
        out_ptr[col] = as<OutT>(r.is_ok() ? *r : nan_v);
    }
    return Error::ok();
}

template <typename OutT>
Error spectral_freq_descriptor_batch_impl(SpectralFreqMetric metric, ArrayRef<f64> x,
                                          usize num_bins, usize num_frames, usize num_channels,
                                          ArrayRef<f64> freqs, MutMatRef<OutT> out) noexcept {
    if (freqs.size() != num_bins) {
        return ErrorCode::InvalidArgument;
    }
    return eval_descriptor_batch_impl<OutT>(
        x, num_bins, num_frames, num_channels, out,
        [metric, freqs](ArrayRef<f64> spec) noexcept -> Result<f64> {
            switch (metric) {
            case SpectralFreqMetric::Centroid: return spectral_centroid(spec, freqs);
            case SpectralFreqMetric::Spread:   return spectral_spread(spec, freqs);
            case SpectralFreqMetric::Slope:    return spectral_slope(spec, freqs);
            case SpectralFreqMetric::Kurtosis: return spectral_kurtosis(spec, freqs);
            case SpectralFreqMetric::Skewness: return spectral_skewness(spec, freqs);
            }
            return ErrorCode::InvalidArgument;
        });
}

template <typename OutT>
Error spectral_mag_descriptor_batch_impl(SpectralMagMetric metric, ArrayRef<f64> x,
                                         usize num_bins, usize num_frames, usize num_channels,
                                         MutMatRef<OutT> out) noexcept {
    return eval_descriptor_batch_impl<OutT>(
        x, num_bins, num_frames, num_channels, out,
        [metric](ArrayRef<f64> spec) noexcept -> Result<f64> {
            switch (metric) {
            case SpectralMagMetric::Decrease: return spectral_decrease(spec);
            case SpectralMagMetric::Crest:    return spectral_crest(spec);
            case SpectralMagMetric::Entropy:  return spectral_entropy(spec);
            case SpectralMagMetric::Flatness: return spectral_flatness(spec);
            }
            return ErrorCode::InvalidArgument;
        });
}

} // namespace

Error spectral_freq_descriptor_batch(SpectralFreqMetric metric, ArrayRef<f64> x, usize num_bins,
                                     usize num_frames, usize num_channels, ArrayRef<f64> freqs,
                                     MutMatRef<f64> out) noexcept {
    return spectral_freq_descriptor_batch_impl<f64>(metric, x, num_bins, num_frames, num_channels,
                                                    freqs, out);
}

Error spectral_freq_descriptor_batch(SpectralFreqMetric metric, ArrayRef<f64> x, usize num_bins,
                                     usize num_frames, usize num_channels, ArrayRef<f64> freqs,
                                     MutMatRef<f32> out) noexcept {
    return spectral_freq_descriptor_batch_impl<f32>(metric, x, num_bins, num_frames, num_channels,
                                                    freqs, out);
}

Error spectral_mag_descriptor_batch(SpectralMagMetric metric, ArrayRef<f64> x, usize num_bins,
                                    usize num_frames, usize num_channels,
                                    MutMatRef<f64> out) noexcept {
    return spectral_mag_descriptor_batch_impl<f64>(metric, x, num_bins, num_frames, num_channels,
                                                   out);
}

Error spectral_mag_descriptor_batch(SpectralMagMetric metric, ArrayRef<f64> x, usize num_bins,
                                    usize num_frames, usize num_channels,
                                    MutMatRef<f32> out) noexcept {
    return spectral_mag_descriptor_batch_impl<f32>(metric, x, num_bins, num_frames, num_channels,
                                                   out);
}

Error spectral_rolloff_point_batch(ArrayRef<f64> x, usize num_bins, usize num_frames,
                                   usize num_channels, ArrayRef<f64> freqs, f64 percentile,
                                   MutMatRef<f64> out) noexcept {
    if (freqs.size() != num_bins) {
        return ErrorCode::InvalidArgument;
    }
    return eval_descriptor_batch_impl<f64>(
        x, num_bins, num_frames, num_channels, out, [freqs, percentile](ArrayRef<f64> spec) noexcept {
            return spectral_rolloff_point(spec, freqs, percentile);
        });
}

Error spectral_rolloff_point_batch(ArrayRef<f64> x, usize num_bins, usize num_frames,
                                   usize num_channels, ArrayRef<f64> freqs, f64 percentile,
                                   MutMatRef<f32> out) noexcept {
    if (freqs.size() != num_bins) {
        return ErrorCode::InvalidArgument;
    }
    return eval_descriptor_batch_impl<f32>(
        x, num_bins, num_frames, num_channels, out, [freqs, percentile](ArrayRef<f64> spec) noexcept {
            return spectral_rolloff_point(spec, freqs, percentile);
        });
}

} // namespace stem::audio
