#include <stem/audio.h>

#include "keel/array.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"
#include "keel/string.h"

namespace {

using namespace keel;
namespace aud = stem::audio;

i32 g_failures = 0;

void check_true(bool cond, const char* expr, i32 line) {
    if (!cond) {
        keel::eprintln("FAIL line %d: %s", line, expr);
        ++g_failures;
    }
}

void check_near(f64 actual, f64 expected, f64 tol, const char* expr, i32 line) {
    if (!(keel::abs(actual - expected) <= tol)) {
        keel::eprintln("FAIL line %d: %s (actual=%.15g, expected=%.15g, tol=%.15g)", line, expr, actual, expected, tol);
        ++g_failures;
    }
}

#define CHECK(cond) check_true((cond), #cond, __LINE__)
#define CHECK_NEAR(a, e, t) check_near((a), (e), (t), #a " ~= " #e, __LINE__)

template <typename T>
bool write_bin(StringRef dir, StringRef name, const T* data, usize count) {
    PathBuf path;
    keel::path_join_into(dir, name, path);
    const auto* bytes = reinterpret_cast<const u8*>(data);
    if (!keel::fs_write_file(StringRef(path.data(), path.size()),
                             ByteRef(bytes, count * sizeof(T)))
             .is_ok()) {
        keel::eprintln("Failed to write output file: %s", path.c_str());
        return false;
    }
    return true;
}

void test_scales() {
    // Mel / ERB roundtrip including tiny near-zero values (log1p/expm1 accuracy)
    const f64 freqs[6] = {0.0, 1e-9, 440.0, 1000.0, 8000.0, 20000.0};
    for (usize i = 0; i < 6; ++i) {
        CHECK_NEAR(aud::mel_to_hz(aud::hz_to_mel(freqs[i])), freqs[i], 1e-11);
        CHECK_NEAR(aud::erb_to_hz(aud::hz_to_erb(freqs[i])), freqs[i], 1e-11);
    }
    CHECK_NEAR(aud::hz_to_mel(1000.0), 2595.0 * keel::log10(1.0 + 1000.0 / 700.0), 1e-12);

    // Bark monotonicity, range, roundtrip, and huge/Inf stability
    CHECK(aud::hz_to_bark(100.0) < aud::hz_to_bark(1000.0));
    CHECK(aud::hz_to_bark(1000.0) < aud::hz_to_bark(10000.0));
    CHECK(aud::bark_to_hz(10.0) > 1000.0);
    for (usize i = 0; i < 6; ++i) {
        CHECK_NEAR(aud::bark_to_hz(aud::hz_to_bark(freqs[i])), freqs[i], 1e-9);
    }
    CHECK_NEAR(aud::hz_to_bark(kInf), 1.22 * 26.28 - 4.422, 1e-12);
    CHECK(keel::is_finite(aud::hz_to_bark(1e200)));

    // NaN & negative rejection across scales
    CHECK(keel::is_nan(aud::hz_to_mel(kNaN)));
    CHECK(keel::is_nan(aud::mel_to_hz(kNaN)));
    CHECK(keel::is_nan(aud::hz_to_bark(kNaN)));
    CHECK(keel::is_nan(aud::bark_to_hz(kNaN)));
    CHECK(keel::is_nan(aud::hz_to_erb(kNaN)));
    CHECK(keel::is_nan(aud::erb_to_hz(kNaN)));
    CHECK(aud::phon_to_sone(kNaN, false).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::phon_to_sone(kNaN, true).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::sone_to_phon(kNaN, false).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::sone_to_phon(kNaN, true).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::phon_to_sone(-1.0, false).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::phon_to_sone(-1.0, true).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::sone_to_phon(-1.0, false).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::sone_to_phon(-1.0, true).error().code == ErrorCode::InvalidArgument);

    // ISO 532-1 loudness roundtrip
    CHECK_NEAR(aud::phon_to_sone(0.0, false).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::sone_to_phon(0.0, false).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::phon_to_sone(40.0, false).value(), 1.0, 1e-14);
    CHECK_NEAR(aud::sone_to_phon(1.0, false).value(), 40.0, 1e-14);
    CHECK_NEAR(aud::phon_to_sone(60.0, false).value(), 4.0, 1e-14);
    CHECK_NEAR(aud::sone_to_phon(aud::phon_to_sone(25.0, false).value(), false).value(), 25.0, 1e-12);
    CHECK_NEAR(aud::sone_to_phon(aud::phon_to_sone(75.0, false).value(), false).value(), 75.0, 1e-12);

    // ISO 532-2 loudness roundtrip including p=0 and p > 120 / p > 144
    const f64 phons[8] = {0.0, 1.0, 20.0, 40.0, 75.0, 110.0, 130.0, 150.0};
    f64 sones[8]{};
    f64 back[8]{};
    CHECK(aud::phon_to_sone(phons, true, sones).is_ok());
    CHECK(aud::sone_to_phon(sones, true, back).is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(back[i], phons[i], 1e-9);
    }
    CHECK_NEAR(sones[0], 0.001, 1e-15);
    CHECK_NEAR(sones[3], 1.0, 1e-14);
    CHECK_NEAR(sones[6], 562.8, 1e-11);
    CHECK_NEAR(sones[7], 1013.2, 1e-11);
    CHECK_NEAR(aud::sone_to_phon(0.0, true).value(), 0.0, 1e-15);
    CHECK_NEAR(aud::sone_to_phon(0.0005, true).value(), 0.0, 1e-15);

    // Overlapping slice aliasing safety in batch conversions
    f64 buf[6] = {100.0, 500.0, 1000.0, 2000.0, 4000.0, 0.0};
    f64 ref_mel[5]{};
    CHECK(aud::hz_to_mel(ArrayRef<f64>(buf, 5), MutArrayRef<f64>(ref_mel, 5)).is_ok());
    CHECK(aud::hz_to_mel(ArrayRef<f64>(buf, 5), MutArrayRef<f64>(buf + 1, 5)).is_ok());
    for (usize i = 0; i < 5; ++i) {
        CHECK_NEAR(buf[i + 1], ref_mel[i], 1e-14);
    }
    // Buffer too small rejected
    CHECK(aud::hz_to_mel(ArrayRef<f64>(buf, 5), MutArrayRef<f64>(ref_mel, 4)).code == ErrorCode::InvalidArgument);
}

void test_descriptors() {
    const f64 freqs[5] = {0.0, 100.0, 200.0, 300.0, 400.0};
    // Symmetric impulse at 200 Hz
    const f64 tone[5] = {0.0, 0.0, 1.0, 0.0, 0.0};
    CHECK_NEAR(aud::spectral_centroid(tone, freqs).value(), 200.0, 1e-14);
    CHECK_NEAR(aud::spectral_spread(tone, freqs).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::spectral_rolloff_point(tone, freqs, 0.95).value(), 200.0, 1e-14);
    CHECK_NEAR(aud::spectral_crest(tone).value(), 5.0, 1e-14);
    CHECK_NEAR(aud::spectral_entropy(tone).value(), 0.0, 1e-14);

    // Flat spectrum
    const f64 flat[5] = {1.0, 1.0, 1.0, 1.0, 1.0};
    CHECK_NEAR(aud::spectral_centroid(flat, freqs).value(), 200.0, 1e-14);
    CHECK_NEAR(aud::spectral_skewness(flat, freqs).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::spectral_slope(flat, freqs).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::spectral_decrease(flat).value(), 0.0, 1e-14);
    CHECK_NEAR(aud::spectral_crest(flat).value(), 1.0, 1e-14);
    CHECK_NEAR(aud::spectral_entropy(flat).value(), 1.0, 1e-14);
    CHECK_NEAR(aud::spectral_flatness(flat).value(), 1.0, 1e-12);
    CHECK(aud::spectral_kurtosis(flat, freqs).value() > 1.0);

    // Overflow / underflow scaling immunity (1e250 spectrum & 1e100 freqs)
    const f64 huge_s[5] = {0.2e250, 1.5e250, 3.0e250, 0.8e250, 0.5e250};
    const f64 unit_s[5] = {0.2, 1.5, 3.0, 0.8, 0.5};
    const f64 huge_f[5] = {0.0, 1e100, 2e100, 3e100, 4e100};
    CHECK_NEAR(aud::spectral_centroid(huge_s, freqs).value(), aud::spectral_centroid(unit_s, freqs).value(), 1e-12);
    CHECK_NEAR(aud::spectral_spread(huge_s, freqs).value(), aud::spectral_spread(unit_s, freqs).value(), 1e-12);
    CHECK_NEAR(aud::spectral_skewness(huge_s, huge_f).value(), aud::spectral_skewness(unit_s, freqs).value(), 1e-12);
    CHECK_NEAR(aud::spectral_kurtosis(huge_s, huge_f).value(), aud::spectral_kurtosis(unit_s, freqs).value(), 1e-12);
    CHECK_NEAR(aud::spectral_decrease(huge_s).value(), aud::spectral_decrease(unit_s).value(), 1e-12);
    CHECK_NEAR(aud::spectral_crest(huge_s).value(), aud::spectral_crest(unit_s).value(), 1e-12);
    CHECK_NEAR(aud::spectral_entropy(huge_s).value(), aud::spectral_entropy(unit_s).value(), 1e-12);
    CHECK_NEAR(aud::spectral_flatness(huge_s).value(), aud::spectral_flatness(unit_s).value(), 1e-12);
    CHECK_NEAR(aud::spectral_rolloff_point(huge_s, freqs, 0.95).value(),
               aud::spectral_rolloff_point(unit_s, freqs, 0.95).value(), 1e-12);

    // NaN & length mismatch rejection
    const f64 nan_s[5] = {1.0, kNaN, 1.0, 1.0, 1.0};
    const f64 short_f[3] = {0.0, 100.0, 200.0};
    CHECK(aud::spectral_centroid(nan_s, freqs).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_spread(nan_s, freqs).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_skewness(nan_s, freqs).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_kurtosis(nan_s, freqs).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_rolloff_point(nan_s, freqs, 0.95).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_rolloff_point(unit_s, freqs, kNaN).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_decrease(nan_s).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_slope(nan_s, freqs).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_crest(nan_s).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_entropy(nan_s).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_flatness(nan_s).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_centroid(tone, short_f).error().code == ErrorCode::InvalidArgument);

    // Flux (L1, L2, L_inf, overflow-safe, complex, NaN, mismatch)
    const f64 s1[3] = {1.0, 2.0, 3.0};
    const f64 s2[3] = {4.0, 6.0, 3.0};
    CHECK_NEAR(aud::spectral_flux(s2, s1, 2.0).value(), 5.0, 1e-14);
    CHECK_NEAR(aud::spectral_flux(s2, s1, 1.0).value(), 7.0, 1e-14);
    CHECK_NEAR(aud::spectral_flux(s2, s1, kInf).value(), 4.0, 1e-14);
    const f64 big1[2] = {0.0, 0.0};
    const f64 big2[2] = {3e200, 4e200};
    CHECK_NEAR(aud::spectral_flux(big2, big1, 2.0).value(), 5e200, 1e188);
    CHECK(aud::spectral_flux(nan_s, flat, 2.0).error().code == ErrorCode::InvalidArgument);
    CHECK(aud::spectral_flux(s2, big1, 2.0).error().code == ErrorCode::InvalidArgument);

    const c64 c1[2] = {c64(1.0, 2.0), c64(-3.0, 4.0)};
    const c64 c2[2] = {c64(4.0, 6.0), c64(-3.0, 4.0)};
    CHECK_NEAR(aud::spectral_flux(c2, c1, 2.0).value(), 5.0, 1e-14);
    CHECK_NEAR(aud::spectral_flux(c2, c1, kInf).value(), 5.0, 1e-14);

    // Empty and zero inputs
    const f64 zeros[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    CHECK_NEAR(aud::spectral_centroid(zeros, freqs).value(), 0.0, 1e-15);
    CHECK_NEAR(aud::spectral_spread(zeros, freqs).value(), 0.0, 1e-15);
    CHECK_NEAR(aud::spectral_flatness(zeros).value(), 0.0, 1e-15);
    CHECK(aud::spectral_centroid({}, {}).error().code == ErrorCode::InvalidArgument);
}

void test_features() {
    // Periodic Hamming including N=1 regression (MATLAB hamming(1,'periodic') == 1)
    f64 w1[1]{};
    aud::hamming_periodic(w1);
    CHECK_NEAR(w1[0], 1.0, 1e-15);

    f64 w[4]{};
    aud::hamming_periodic(w);
    CHECK_NEAR(w[0], 0.08, 1e-14);
    CHECK_NEAR(w[1], 0.54, 1e-14);
    CHECK_NEAR(w[2], 1.00, 1e-14);
    CHECK_NEAR(w[3], 0.54, 1e-14);

    // Mel filterbank (`B x H` column-major)
    constexpr usize B = 8;
    constexpr usize NFFT = 64;
    constexpr usize H = NFFT / 2 + 1;
    f64 fb[B * H]{};
    f64 cf[B]{};
    CHECK(aud::mel_filterbank(16000.0, B, NFFT, MutMatRef<f64>(fb, B, H), cf).is_ok());
    for (usize b = 0; b < B; ++b) {
        CHECK(cf[b] > 0.0 && cf[b] < 8000.0);
        if (b > 0) CHECK(cf[b] > cf[b - 1]);
        f64 row_sum = 0.0;
        for (usize k = 0; k < H; ++k) {
            CHECK(fb[b + k * B] >= 0.0);
            row_sum += fb[b + k * B];
        }
        CHECK(row_sum > 0.0);
    }
    // Overflow & invalid arg guards in mel_filterbank
    CHECK(aud::mel_filterbank(16000.0, Limits<usize>::kMax, 64, MutMatRef<f64>(fb, B, H), cf).code ==
          ErrorCode::InvalidArgument);
    CHECK(aud::mel_filterbank(kNaN, B, NFFT, MutMatRef<f64>(fb, B, H), cf).code == ErrorCode::InvalidArgument);
    CHECK(aud::mel_filterbank(16000.0, B, 0, MutMatRef<f64>(fb, B, H), cf).code == ErrorCode::InvalidArgument);

    // audio_delta chunk continuity & aliasing (in-place and forward-overlapping)
    const f64 x[8] = {1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0};
    f64 y_full[8]{};
    CHECK(aud::audio_delta(x, 5, y_full).is_ok());

    f64 y_part[8]{};
    f64 zf[4]{};
    CHECK(aud::audio_delta(ArrayRef<f64>(x, 3), 5, ArrayRef<f64>{}, MutArrayRef<f64>(y_part, 3), zf).is_ok());
    CHECK(aud::audio_delta(ArrayRef<f64>(x + 3, 5), 5, ArrayRef<f64>(zf, 4), MutArrayRef<f64>(y_part + 3, 5), zf)
              .is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(y_part[i], y_full[i], 1e-14);
    }

    // In-place & forward-overlapping aliasing
    f64 alias_buf[9] = {1.0, 2.0, 4.0, 7.0, 11.0, 16.0, 22.0, 29.0, 0.0};
    CHECK(aud::audio_delta(ArrayRef<f64>(alias_buf, 8), 5, MutArrayRef<f64>(alias_buf + 1, 8)).is_ok());
    for (usize i = 0; i < 8; ++i) {
        CHECK_NEAR(alias_buf[i + 1], y_full[i], 1e-14);
    }

    // Invalid window length rejected
    CHECK(aud::audio_delta(x, 4, y_full).code == ErrorCode::InvalidArgument);
    CHECK(aud::audio_delta(x, 1, y_full).code == ErrorCode::InvalidArgument);
}

void test_cepstral_mfcc_gtcc() {
    // Slaney band edges
    f64 edges[42]{};
    CHECK(aud::slaney_mel_band_edges(edges).is_ok());
    f64 tiny_edges[2]{};
    CHECK(aud::slaney_mel_band_edges(tiny_edges).code == ErrorCode::InvalidArgument);
    CHECK_NEAR(edges[0], 133.33333333333333, 1e-12);
    for (usize i = 1; i < 42; ++i) {
        CHECK(edges[i] > edges[i - 1]);
    }

    // Slaney filterbank (`40 x H` column-major) + NaN edge robustness
    constexpr usize NFFT = 480;
    constexpr usize H = NFFT / 2 + 1;
    Array<f64> fb(40 * H);
    CHECK(aud::slaney_mel_filterbank(16000.0, NFFT, edges, MutMatRef<f64>(fb.as_mut_ref(), 40, H)).is_ok());
    for (usize b = 0; b < 40; ++b) {
        f64 sum = 0.0;
        for (usize j = 0; j < H; ++j) {
            CHECK(fb[b + j * 40] >= 0.0);
            sum += fb[b + j * 40];
        }
        CHECK(sum > 0.0);
    }
    const f64 nan_edges[3] = {100.0, kNaN, 300.0};
    Array<f64> fb1(H);
    CHECK(aud::slaney_mel_filterbank(16000.0, NFFT, nan_edges, MutMatRef<f64>(fb1.as_mut_ref(), 1, H)).is_ok());
    for (usize j = 0; j < H; ++j) {
        CHECK_NEAR(fb1[j], 0.0, 1e-15);
    }

    // Gammatone filterbank (`4 x H` column-major) + high-bandwidth / invalid-cf guards
    const f64 fc[4] = {200.0, 600.0, 1500.0, 3500.0};
    Array<f64> gb(4 * H);
    CHECK(aud::gammatone_filterbank(16000.0, fc, NFFT, true, MutMatRef<f64>(gb.as_mut_ref(), 4, H)).is_ok());
    for (usize b = 0; b < 4; ++b) {
        f64 max_v = 0.0;
        usize max_k = 0;
        for (usize k = 0; k < H; ++k) {
            const f64 v = gb[b + k * 4];
            CHECK(keel::is_finite(v) && v >= 0.0);
            if (v > max_v) {
                max_v = v;
                max_k = k;
            }
        }
        const f64 peak_hz = keel::as<f64>(max_k) * 16000.0 / keel::as<f64>(NFFT);
        CHECK(keel::abs(peak_hz - fc[b]) < 100.0);
    }
    // Extreme b_rad * t (regression: no exp(+inf) overflow)
    const f64 fc_hi[1] = {5000.0};
    Array<f64> gb_hi(H);
    CHECK(aud::gammatone_filterbank(100.0, fc_hi, NFFT, true, MutMatRef<f64>(gb_hi.as_mut_ref(), 1, H)).is_ok());
    for (usize k = 0; k < H; ++k) {
        CHECK(keel::is_finite(gb_hi[k]) && gb_hi[k] >= 0.0);
    }
    const f64 fc_bad[1] = {-10.0};
    CHECK(aud::gammatone_filterbank(16000.0, fc_bad, NFFT, true, MutMatRef<f64>(gb_hi.as_mut_ref(), 1, H)).code ==
          ErrorCode::InvalidArgument);
    const f64 fc_nan[1] = {kNaN};
    CHECK(aud::gammatone_filterbank(16000.0, fc_nan, NFFT, true, MutMatRef<f64>(gb_hi.as_mut_ref(), 1, H)).code ==
          ErrorCode::InvalidArgument);

    // Cepstral coefficients (f64 and f32, including f32 zero-entry floor regression)
    const f64 spec[8] = {1.0, 2.0, 4.0, 8.0, 8.0, 4.0, 2.0, 1.0};
    f64 c_log[6]{};
    f64 c_cbrt[6]{};
    f64 c_none[6]{};
    CHECK(aud::cepstral_coefficients(MatRef<f64>(spec, 4, 2), 3, aud::CepstralRectification::Log,
                                     MutMatRef<f64>(c_log, 2, 3))
              .is_ok());
    CHECK(aud::cepstral_coefficients(MatRef<f64>(spec, 4, 2), 3, aud::CepstralRectification::CubicRoot,
                                     MutMatRef<f64>(c_cbrt, 2, 3))
              .is_ok());
    CHECK(aud::cepstral_coefficients(MatRef<f64>(spec, 4, 2), 3, aud::CepstralRectification::None,
                                     MutMatRef<f64>(c_none, 2, 3))
              .is_ok());
    CHECK(keel::is_finite(c_log[0]) && keel::is_finite(c_cbrt[0]) && keel::is_finite(c_none[0]));
    // Negative rejected for log/cubic-root, allowed for none
    const f64 neg_spec[4] = {1.0, -1.0, 2.0, 3.0};
    f64 c_bad[2]{};
    CHECK(aud::cepstral_coefficients(MatRef<f64>(neg_spec, 4, 1), 2, aud::CepstralRectification::Log,
                                     MutMatRef<f64>(c_bad, 1, 2))
              .code == ErrorCode::InvalidArgument);
    CHECK(aud::cepstral_coefficients(MatRef<f64>(neg_spec, 4, 1), 2, aud::CepstralRectification::None,
                                     MutMatRef<f64>(c_bad, 1, 2))
              .is_ok());
    // Overflow guard on num_bands * num_frames via MatRef
    CHECK(aud::cepstral_coefficients(MatRef<f64>(spec, Limits<usize>::kMax / 2, 4), 2,
                                     aud::CepstralRectification::Log, MutMatRef<f64>(c_bad, 1, 2))
              .code == ErrorCode::InvalidArgument);

    const f32 spec_f[8] = {1.0f, 2.0f, 4.0f, 8.0f, 8.0f, 4.0f, 2.0f, 1.0f};
    f32 cf_out[6]{};
    CHECK(aud::cepstral_coefficients(MatRef<f32>(spec_f, 4, 2), 3, aud::CepstralRectification::Log,
                                     MutMatRef<f32>(cf_out, 2, 3))
              .is_ok());
    for (usize i = 0; i < 6; ++i) {
        CHECK_NEAR(keel::as<f64>(cf_out[i]), c_log[i], 1e-5);
    }
    const f32 spec_f0[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    f32 cf0_out[3]{};
    CHECK(aud::cepstral_coefficients(MatRef<f32>(spec_f0, 4, 1), 3, aud::CepstralRectification::Log,
                                     MutMatRef<f32>(cf0_out, 1, 3))
              .is_ok());
    CHECK_NEAR(keel::as<f64>(cf0_out[0]), -18.5758152008057, 1e-4);

    // MFCC and GTCC on a 0.25s 16kHz synthetic tone
    constexpr f64 kFs = 16000.0;
    constexpr usize kN = 4000;
    Array<f64> sig(kN);
    for (usize i = 0; i < kN; ++i) {
        const f64 t = keel::as<f64>(i) / kFs;
        sig[i] = 0.6 * keel::sin(kTau * 440.0 * t) + 0.3 * keel::sin(kTau * 880.0 * t);
    }
    const usize n_frames = aud::audio_frame_count(kN, kFs, 0.03, 0.02);
    CHECK(n_frames > 10);
    constexpr usize kNC = 13;
    constexpr usize kCols = kNC + 1;
    Array<f64> mfcc_c(n_frames * kCols);
    Array<f64> mfcc_d(n_frames * kCols);
    Array<f64> mfcc_dd(n_frames * kCols);
    CHECK(aud::mfcc(sig, kFs, kNC, MutMatRef<f64>(mfcc_c.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(mfcc_d.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(mfcc_dd.as_mut_ref(), n_frames, kCols))
              .is_ok());
    for (usize i = 0; i < mfcc_c.size(); ++i) {
        CHECK(keel::is_finite(mfcc_c[i]));
        CHECK(keel::is_finite(mfcc_d[i]));
        CHECK(keel::is_finite(mfcc_dd[i]));
    }
    // Atomic error: undersized delta must fail before mutating coeffs
    Array<f64> sentinel(n_frames * kCols, -999.0);
    f64 tiny_delta[1]{};
    CHECK(aud::mfcc(sig, kFs, kNC, MutMatRef<f64>(sentinel.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(tiny_delta, 1, 1))
              .code == ErrorCode::InvalidArgument);
    CHECK_NEAR(sentinel[0], -999.0, 1e-15);

    Array<f64> gtcc_c(n_frames * kCols);
    Array<f64> gtcc_d(n_frames * kCols);
    Array<f64> gtcc_dd(n_frames * kCols);
    CHECK(aud::gtcc(sig, kFs, kNC, MutMatRef<f64>(gtcc_c.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(gtcc_d.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(gtcc_dd.as_mut_ref(), n_frames, kCols))
              .is_ok());
    for (usize i = 0; i < gtcc_c.size(); ++i) {
        CHECK(keel::is_finite(gtcc_c[i]));
        CHECK(keel::is_finite(gtcc_d[i]));
        CHECK(keel::is_finite(gtcc_dd[i]));
    }
    CHECK(aud::gtcc(sig, kFs, kNC, MutMatRef<f64>(sentinel.as_mut_ref(), n_frames, kCols),
                    MutMatRef<f64>(tiny_delta, 1, 1))
              .code == ErrorCode::InvalidArgument);
    CHECK_NEAR(sentinel[0], -999.0, 1e-15);

    // Huge sample_rate overflow safety in audio_frame_count
    CHECK(aud::audio_frame_count(1000, 1e300, 0.03, 0.02) == 0);
}

void test_pitch_and_harmonic_ratio() {
    constexpr f64 kFs = 8000.0;
    constexpr usize kN = 1600; // 0.2 s
    constexpr f64 kF0 = 200.0;
    Array<f64> tone(kN);
    for (usize i = 0; i < kN; ++i) {
        const f64 t = keel::as<f64>(i) / kFs;
        tone[i] = 1.0 * keel::sin(kTau * kF0 * t) + 0.5 * keel::sin(kTau * 2.0 * kF0 * t) +
                  0.3 * keel::sin(kTau * 3.0 * kF0 * t) + 0.2 * keel::sin(kTau * 4.0 * kF0 * t);
    }

    const usize n_pitch = aud::audio_frame_count(kN, kFs, 0.052, 0.042);
    CHECK(n_pitch > 5);
    Array<f64> f0(n_pitch);

    const aud::PitchMethod methods[5] = {
        aud::PitchMethod::Ncf,
        aud::PitchMethod::Cep,
        aud::PitchMethod::Pef,
        aud::PitchMethod::Lhs,
        aud::PitchMethod::Srh,
    };
    for (usize m = 0; m < 5; ++m) {
        aud::PitchOptions opts{50.0, 400.0, methods[m]};
        CHECK(aud::pitch(tone, kFs, opts, f0).is_ok());
        for (usize i = 1; i + 1 < n_pitch; ++i) {
            CHECK(keel::abs(f0[i] - kF0) < 10.0);
        }
    }

    // Extreme amplitude scaling immunity (1e180) for NCF, CEP, PEF, SRH, HR
    Array<f64> huge_tone(kN);
    for (usize i = 0; i < kN; ++i) {
        huge_tone[i] = tone[i] * 1e180;
    }
    Array<f64> f0_huge(n_pitch);
    CHECK(aud::pitch(huge_tone, kFs, {50.0, 400.0, aud::PitchMethod::Ncf}, f0_huge).is_ok());
    CHECK(keel::abs(f0_huge[n_pitch / 2] - kF0) < 10.0);
    CHECK(aud::pitch(huge_tone, kFs, {50.0, 400.0, aud::PitchMethod::Cep}, f0_huge).is_ok());
    CHECK(keel::abs(f0_huge[n_pitch / 2] - kF0) < 10.0);
    CHECK(aud::pitch(huge_tone, kFs, {50.0, 400.0, aud::PitchMethod::Pef}, f0_huge).is_ok());
    CHECK(keel::abs(f0_huge[n_pitch / 2] - kF0) < 10.0);
    CHECK(aud::pitch(huge_tone, kFs, {50.0, 400.0, aud::PitchMethod::Srh}, f0_huge).is_ok());
    CHECK(keel::abs(f0_huge[n_pitch / 2] - kF0) < 10.0);

    // Constant signal (rank-deficient autocorrelation for Levinson-Durbin in SRH)
    Array<f64> dc_sig(kN, 2.5);
    CHECK(aud::pitch(dc_sig, kFs, {50.0, 400.0, aud::PitchMethod::Srh}, f0_huge).is_ok());
    for (usize i = 0; i < n_pitch; ++i) {
        CHECK(keel::is_finite(f0_huge[i]));
    }

    // High max_freq > fs (regression: NCF must never select lag 0; LHS/SRH must not overflow i64)
    CHECK(aud::pitch(tone, kFs, {50.0, 1e18, aud::PitchMethod::Ncf}, f0_huge).is_ok());
    for (usize i = 0; i < n_pitch; ++i) {
        CHECK(keel::is_finite(f0_huge[i]) && f0_huge[i] > 0.0);
    }
    CHECK(aud::pitch(tone, kFs, {50.0, 1e18, aud::PitchMethod::Lhs}, f0_huge).code == ErrorCode::InvalidArgument);
    CHECK(aud::pitch(tone, kFs, {50.0, 1e18, aud::PitchMethod::Srh}, f0_huge).is_ok());

    const usize n_hr = aud::audio_frame_count(kN, kFs, 0.03, 0.02);
    CHECK(n_hr > 5);
    Array<f64> hr(n_hr);
    CHECK(aud::harmonic_ratio(tone, kFs, hr).is_ok());
    for (usize i = 0; i < n_hr; ++i) {
        CHECK(hr[i] > 0.75 && hr[i] <= 1.0);
    }
    Array<f64> hr_huge(n_hr);
    CHECK(aud::harmonic_ratio(huge_tone, kFs, hr_huge).is_ok());
    for (usize i = 0; i < n_hr; ++i) {
        CHECK(hr_huge[i] > 0.75 && hr_huge[i] <= 1.0);
    }

    // Higher frequency pure tone (440 Hz)
    Array<f64> tone440(kN);
    for (usize i = 0; i < kN; ++i) {
        tone440[i] = keel::sin(kTau * 440.0 * keel::as<f64>(i) / kFs);
    }
    CHECK(aud::harmonic_ratio(tone440, kFs, hr).is_ok());
    for (usize i = 0; i < n_hr; ++i) {
        CHECK(hr[i] > 0.9 && hr[i] <= 1.0);
    }
}

void test_units_layouts_and_mixdown() {
    // dB <-> linear amplitude & power round-trips
    CHECK_NEAR(aud::amp_to_db(1.0), 0.0, 1e-13);
    CHECK_NEAR(aud::amp_to_db(0.5), -6.020599913279624, 1e-12);
    CHECK_NEAR(aud::amp_to_db(0.0, -120.0), -120.0, 1e-13);
    CHECK_NEAR(aud::db_to_amp(-20.0), 0.1, 1e-14);
    CHECK_NEAR(aud::power_to_db(100.0), 20.0, 1e-12);
    CHECK_NEAR(aud::db_to_power(30.0), 1000.0, 1e-10);

    CHECK_NEAR(as<f64>(aud::amp_to_db(1.0f)), 0.0, 1e-6);
    CHECK_NEAR(as<f64>(aud::db_to_amp(-6.0f)), as<f64>(keel::pow(10.0, -0.3)), 1e-6);

    // MIDI <-> Hz
    CHECK_NEAR(aud::hz_to_midi(440.0), 69.0, 1e-13);
    CHECK_NEAR(aud::midi_to_hz(69.0), 440.0, 1e-12);
    CHECK_NEAR(aud::midi_to_hz(60.0), 261.6255653005986, 1e-10);
    CHECK_NEAR(as<f64>(aud::hz_to_midi(880.0f)), 81.0, 1e-5);
    CHECK(keel::is_nan(aud::hz_to_midi(0.0)));

    // Overlapping batch slice safety
    f64 buf[5] = {0.0, 0.1, 1.0, 10.0, 0.0};
    CHECK(aud::amp_to_db(ArrayRef<f64>(buf, 4), MutArrayRef<f64>(buf + 1, 4), -100.0).is_ok());
    CHECK_NEAR(buf[1], -100.0, 1e-12);
    CHECK_NEAR(buf[2], -20.0, 1e-12);
    CHECK_NEAR(buf[3], 0.0, 1e-12);
    CHECK_NEAR(buf[4], 20.0, 1e-12);

    // Mid-Side round-trip (out-of-place and in-place)
    f32 l[4] = {1.0f, 0.5f, -0.25f, 0.8f};
    f32 r[4] = {0.2f, -0.5f, 0.75f, 0.8f};
    f32 m[4]{}, s[4]{}, l2[4]{}, r2[4]{};
    CHECK(aud::lr_to_ms(l, r, m, s).is_ok());
    CHECK(aud::ms_to_lr(m, s, l2, r2).is_ok());
    for (usize i = 0; i < 4; ++i) {
        CHECK_NEAR(as<f64>(l2[i]), as<f64>(l[i]), 1e-6);
        CHECK_NEAR(as<f64>(r2[i]), as<f64>(r[i]), 1e-6);
    }

    // 5.1 surround roles & ITU-R BS.775 stereo mixdown (LFE must be excluded!)
    CHECK(aud::arrangement_channel_count(aud::ChannelArrangement::Surround51) == 6u);
    CHECK(aud::arrangement_channel_count(aud::ChannelArrangement::Atmos714) == 12u);
    aud::SpeakerRole roles51[6]{};
    CHECK(aud::arrangement_roles(aud::ChannelArrangement::Surround51, roles51).is_ok());
    CHECK_NEAR(aud::speaker_bs1770_weight(roles51[0]), 1.0, 1e-15);  // L
    CHECK_NEAR(aud::speaker_bs1770_weight(roles51[3]), 0.0, 1e-15);  // LFE
    CHECK_NEAR(aud::speaker_bs1770_weight(roles51[4]), 1.41, 1e-15); // Ls

    const f64 frame51[6] = {0.2, 0.4, 1.0, 99.0 /*LFE*/, 0.6, 0.8};
    f64 stereo_out[2]{};
    CHECK(aud::mixdown_interleaved_to_stereo(frame51, aud::ChannelArrangement::Surround51, stereo_out).is_ok());
    CHECK_NEAR(stereo_out[0], 0.2 + keel::kInvSqrt2 * (1.0 + 0.6), 1e-12);
    CHECK_NEAR(stereo_out[1], 0.4 + keel::kInvSqrt2 * (1.0 + 0.8), 1e-12);

    // Planar mixdown_to_stereo (f64 & f32) including Atmos 7.1.4 (12 ch)
    f32 atmos_ch[12][4]{};
    ArrayRef<f32> atmos_refs[12];
    for (usize c = 0; c < 12; ++c) {
        for (usize i = 0; i < 4; ++i) {
            atmos_ch[c][i] = (c == 3u) ? 50.0f /*LFE*/ : 0.25f;
        }
        atmos_refs[c] = ArrayRef<f32>(atmos_ch[c], 4);
    }
    aud::SpeakerRole atmos_roles[12]{};
    CHECK(aud::arrangement_roles(aud::ChannelArrangement::Atmos714, atmos_roles).is_ok());
    f32 pl_l[4]{}, pl_r[4]{};
    CHECK(aud::mixdown_to_stereo(ArrayRef<ArrayRef<f32>>(atmos_refs, 12), atmos_roles, pl_l, pl_r).is_ok());
    CHECK(pl_l[0] > 0.5f && pl_l[0] < 2.0f);
    CHECK_NEAR(as<f64>(pl_l[0]), as<f64>(pl_r[0]), 1e-6);
}

void test_weighting_and_ebu_r128() {
    // 1. IEC 61672-1 analytical A/B/C/Z weighting reference values
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::A, 1000.0).value(), 0.0, 1e-12);
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::B, 1000.0).value(), 0.0, 1e-12);
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::C, 1000.0).value(), 0.0, 1e-12);
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::Z, 50.0).value(), 0.0, 1e-12);
    // IEC 61672-1 Table 3 nominal A-weighting: -19.1 dB @ 100 Hz, +1.0 dB @ 4000 Hz; C-weighting: -3.0 dB @ 31.5 Hz
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::A, 100.0).value(), -19.14, 0.05);
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::A, 4000.0).value(), 0.96, 0.05);
    CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::C, 31.5).value(), -3.01, 0.05);

    // 2. Time-domain IIR A-weighting steady-state sine response at 48 kHz matches analytical curve
    constexpr f64 kFs = 48000.0;
    constexpr usize kN = 24000;
    const f64 test_freqs[3] = {100.0, 1000.0, 4000.0};
    for (usize fi = 0; fi < 3; ++fi) {
        const f64 f0 = test_freqs[fi];
        Array<f64> x(kN), y(kN);
        for (usize n = 0; n < kN; ++n) {
            x[n] = keel::sin(kTau * f0 * as<f64>(n) / kFs);
        }
        CHECK(aud::apply_weighting(aud::WeightingCurve::A, kFs, x, y).is_ok());
        // Measure steady-state peak over second half
        f64 peak = 0.0;
        for (usize n = kN / 2; n < kN; ++n) {
            const f64 ay = keel::abs(y[n]);
            if (ay > peak) peak = ay;
        }
        const f64 meas_db = aud::amp_to_db(peak);
        const f64 expect_db = aud::weighting_gain_db(aud::WeightingCurve::A, f0).value();
        CHECK_NEAR(meas_db, expect_db, 0.25);
    }

    // 3. EBU Tech 3341 Test 1 & 2: 1000 Hz stereo sine at -23.0 dBFS => -23.0 LUFS (+/- 0.1 LU)
    {
        constexpr usize kFrames = 48000 * 4; // 4 seconds (covers Momentary, Short-Term, Integrated)
        const f64 amp = aud::db_to_amp(-23.0);
        Array<f64> st_inter(kFrames * 2u);
        for (usize n = 0; n < kFrames; ++n) {
            const f64 s = amp * keel::sin(kTau * 997.0 * as<f64>(n) / kFs);
            st_inter[n * 2u + 0u] = s;
            st_inter[n * 2u + 1u] = s;
        }
        auto lr_res = aud::measure_loudness_interleaved(st_inter, 2u, kFs, aud::ChannelArrangement::Stereo);
        CHECK(lr_res.is_ok());
        const aud::LoudnessResult& r = lr_res.value();
        CHECK_NEAR(r.integrated_lufs, -23.0, 0.1);
        CHECK_NEAR(r.momentary_lufs, -23.0, 0.1);
        CHECK_NEAR(r.short_term_lufs, -23.0, 0.1);
        CHECK_NEAR(r.loudness_range_lu, 0.0, 0.15);

        // Arbitrary small chunking (17 frames/call) must match one-shot measurement!
        auto m_res = aud::EbuR128Meter::create(kFs, 2u, aud::ChannelArrangement::Stereo);
        CHECK(m_res.is_ok());
        aud::EbuR128Meter meter = keel::move(m_res.value());
        usize pos = 0;
        while (pos < kFrames) {
            const usize rem = kFrames - pos;
            const usize ch_frames = (rem < 17u) ? rem : usize{17};
            CHECK(meter.process_interleaved(st_inter.as_ref().slice(pos * 2u, ch_frames * 2u)).is_ok());
            pos += ch_frames;
        }
        const aud::LoudnessResult r_chunk = meter.snapshot();
        CHECK_NEAR(r_chunk.integrated_lufs, r.integrated_lufs, 1e-12);
        CHECK_NEAR(r_chunk.true_peak_dbtp, r.true_peak_dbtp, 1e-12);
    }

    // 4. EBU Tech 3341 Relative Gate (-10 LU) test:
    //    Appending 4s of -40 LUFS (17 LU quieter => strictly below Gamma_r) must leave Integrated LUFS
    //    identical to the 4s (-23 LUFS) + 1s silence signal!
    {
        constexpr usize kN1 = 48000 * 4;
        constexpr usize kGap = 48000 * 1;
        constexpr usize kN2 = 48000 * 4;
        const f64 a1 = aud::db_to_amp(-23.0);
        const f64 a2 = aud::db_to_amp(-40.0);
        Array<f64> sig((kN1 + kGap + kN2) * 2u);
        for (usize n = 0; n < kN1 + kGap + kN2; ++n) {
            const f64 amp = (n < kN1) ? a1 : ((n < kN1 + kGap) ? 0.0 : a2);
            const f64 s = amp * keel::sin(kTau * 997.0 * as<f64>(n) / kFs);
            sig[n * 2u + 0u] = s;
            sig[n * 2u + 1u] = s;
        }
        const aud::LoudnessResult r_ref =
            aud::measure_loudness_interleaved(sig.as_ref().slice(0, (kN1 + kGap) * 2u), 2u, kFs,
                                              aud::ChannelArrangement::Stereo)
                .value();
        const aud::LoudnessResult r_with_quiet =
            aud::measure_loudness_interleaved(sig, 2u, kFs, aud::ChannelArrangement::Stereo).value();
        CHECK_NEAR(r_with_quiet.integrated_lufs, r_ref.integrated_lufs, 1e-12);
        CHECK_NEAR(r_with_quiet.integrated_lufs, -23.166, 0.05);
    }

    // 5. ITU-R BS.1770-5 Annex 2 Inter-Sample True Peak test:
    //    fs/4 = 12 kHz cosine shifted by pi/4 (with smooth 64-sample raised-cosine fade-in/out to avoid step Gibbs overshoot)
    //    has sample peak cos(pi/4) = -3.01 dBFS, while 4x oversampled True Peak recovers ~0.00 dBTP!
    {
        constexpr usize kTpN = 4800;
        constexpr usize kFade = 64;
        Array<f32> tp_sig(kTpN);
        for (usize n = 0; n < kTpN; ++n) {
            f64 env = 1.0;
            if (n < kFade) {
                env = 0.5 * (1.0 - keel::cos(kPi * as<f64>(n) / as<f64>(kFade)));
            } else if (n + kFade >= kTpN) {
                env = 0.5 * (1.0 - keel::cos(kPi * as<f64>(kTpN - 1u - n) / as<f64>(kFade)));
            }
            tp_sig[n] = as<f32>(env * keel::cos(0.5 * kPi * as<f64>(n) + 0.25 * kPi));
        }
        const aud::LoudnessResult r = aud::measure_loudness_mono(tp_sig.as_ref(), kFs, true).value();
        CHECK_NEAR(r.sample_peak_dbfs, -3.0103, 0.02);
        CHECK_NEAR(r.true_peak_dbtp, 0.0, 0.05);
    }

    // 6. Sample-rate invariance (44.1 kHz & 96 kHz vs 48 kHz on -20 dBFS 997 Hz stereo tone)
    for (const f64 fs_alt : {44100.0, 96000.0}) {
        const usize n_alt = as<usize>(fs_alt * 3.0);
        const f64 amp = aud::db_to_amp(-20.0);
        Array<f32> s_alt(n_alt * 2u);
        for (usize n = 0; n < n_alt; ++n) {
            const f32 v = as<f32>(amp * keel::sin(kTau * 997.0 * as<f64>(n) / fs_alt));
            s_alt[n * 2u + 0u] = v;
            s_alt[n * 2u + 1u] = v;
        }
        const aud::LoudnessResult r =
            aud::measure_loudness_interleaved(s_alt.as_ref(), 2u, fs_alt, aud::ChannelArrangement::Stereo).value();
        CHECK_NEAR(r.integrated_lufs, -20.0, 0.15);
    }

    // 7. EBU Tech 3342 non-zero LRA (~20 LU), planar measurement, custom roles, per-channel peaks & reset(),
    //    plus WeightingCurve::K & chunked WeightingFilter:
    {
        CHECK_NEAR(aud::weighting_gain_db(aud::WeightingCurve::K, 4000.0).value(), 3.99, 0.15);
        auto wf = aud::WeightingFilter::create(aud::WeightingCurve::K, kFs).value();
        Array<f32> kx(1024), ky_str(1024), ky_one(1024);
        for (usize i = 0; i < 1024; ++i) kx[i] = as<f32>(keel::sin(0.11 * as<f64>(i)));
        CHECK(aud::apply_weighting(aud::WeightingCurve::K, kFs, kx.as_ref(), ky_one.as_mut_ref()).is_ok());
        CHECK(wf.process(kx.as_ref().slice(0, 333), ky_str.as_mut_ref().slice(0, 333)).is_ok());
        CHECK(wf.process(kx.as_ref().slice(333, 691), ky_str.as_mut_ref().slice(333, 691)).is_ok());
        for (usize i = 0; i < 1024; ++i) {
            CHECK_NEAR(as<f64>(ky_str[i]), as<f64>(ky_one[i]), 1e-6);
        }

        // 6s at -30 dBFS followed by 6s at -10 dBFS => LRA ~ 20 LU
        constexpr usize kHalf = 48000 * 6;
        Array<f32> ch_l(kHalf * 2u), ch_r(kHalf * 2u);
        const f64 alo = aud::db_to_amp(-30.0);
        const f64 ahi = aud::db_to_amp(-10.0);
        for (usize n = 0; n < kHalf * 2u; ++n) {
            const f64 a = (n < kHalf) ? alo : ahi;
            const f32 s = as<f32>(a * keel::sin(kTau * 997.0 * as<f64>(n) / kFs));
            ch_l[n] = s;
            ch_r[n] = s * 0.5f;
        }
        const ArrayRef<f32> planes[2] = {ch_l.as_ref(), ch_r.as_ref()};
        const aud::LoudnessResult rp =
            aud::measure_loudness_planar(ArrayRef<ArrayRef<f32>>(planes, 2), kFs, aud::ChannelArrangement::Stereo).value();
        CHECK(rp.loudness_range_lu > 18.0 && rp.loudness_range_lu < 21.5);

        const aud::SpeakerRole custom_roles[2] = {aud::SpeakerRole::Left, aud::SpeakerRole::Right};
        auto cm = aud::EbuR128Meter::create_with_roles(kFs, custom_roles, true).value();
        CHECK(cm.process_planar(ArrayRef<ArrayRef<f32>>(planes, 2)).is_ok());
        CHECK(cm.channel_sample_peak_linear(0) > cm.channel_sample_peak_linear(1));
        CHECK(cm.channel_true_peak_linear(0) > cm.channel_true_peak_linear(1));
        CHECK_NEAR(cm.channel_true_peak_dbtp(0), -10.0, 0.1);
        cm.reset();
        CHECK(!keel::is_finite(cm.snapshot().integrated_lufs));
    }
}

void test_f32_overloads() {
    constexpr f32 kFs = 16000.0f;
    constexpr usize kN = 3200; // 0.2s
    Array<f32> x32(kN);
    Array<f64> x64(kN);
    for (usize i = 0; i < kN; ++i) {
        const f64 v = 0.8 * keel::sin(kTau * 220.0 * as<f64>(i) / 16000.0) +
                      0.3 * keel::sin(kTau * 440.0 * as<f64>(i) / 16000.0);
        x64[i] = v;
        x32[i] = as<f32>(v);
    }

    // Scales & descriptors f32
    f32 mel_buf[3] = {100.0f, 1000.0f, 4000.0f};
    CHECK(aud::hz_to_mel(mel_buf, mel_buf).is_ok());
    CHECK(aud::mel_to_hz(mel_buf, mel_buf).is_ok());
    CHECK_NEAR(as<f64>(mel_buf[1]), 1000.0, 1e-3);

    const f32 spec32[4] = {0.1f, 0.5f, 0.3f, 0.1f};
    const f32 freq32[4] = {100.0f, 200.0f, 300.0f, 400.0f};
    const f64 spec64[4] = {0.1, 0.5, 0.3, 0.1};
    const f64 freq64[4] = {100.0, 200.0, 300.0, 400.0};
    CHECK_NEAR(as<f64>(aud::spectral_centroid(spec32, freq32).value()),
               aud::spectral_centroid(spec64, freq64).value(), 1e-4);
    CHECK_NEAR(as<f64>(aud::spectral_flatness(spec32).value()),
               aud::spectral_flatness(spec64).value(), 1e-5);

    // MFCC, GTCC, Pitch & Harmonic Ratio f32 vs f64
    const usize nf = aud::audio_frame_count(kN, 16000.0, 0.03, 0.02);
    Array<f32> mfcc32(nf * 14u), gtcc32(nf * 14u);
    Array<f64> mfcc64(nf * 14u), gtcc64(nf * 14u);
    CHECK(aud::mfcc(x32, kFs, 13u, MutMatRef<f32>(mfcc32.as_mut_ref(), nf, 14u)).is_ok());
    CHECK(aud::mfcc(x64, 16000.0, 13u, MutMatRef<f64>(mfcc64.as_mut_ref(), nf, 14u)).is_ok());
    CHECK_NEAR(as<f64>(mfcc32[0]), mfcc64[0], 1e-4);

    CHECK(aud::gtcc(x32, kFs, 13u, MutMatRef<f32>(gtcc32.as_mut_ref(), nf, 14u)).is_ok());
    CHECK(aud::gtcc(x64, 16000.0, 13u, MutMatRef<f64>(gtcc64.as_mut_ref(), nf, 14u)).is_ok());
    CHECK_NEAR(as<f64>(gtcc32[0]), gtcc64[0], 1e-4);

    const usize np = aud::audio_frame_count(kN, 16000.0, 0.052, 0.042);
    Array<f32> p32(np), hr32(nf);
    CHECK(aud::pitch(x32, kFs, p32).is_ok());
    CHECK(keel::abs(as<f64>(p32[np / 2]) - 220.0) < 10.0);
    CHECK(aud::harmonic_ratio(x32, kFs, hr32).is_ok());
    CHECK(hr32[nf / 2] > 0.8f);
}

i32 dump_reference(StringRef dir) {
    // 1. Perceptual scales
    {
        const f64 hz[10] = {0.0, 50.0, 100.0, 440.0, 1000.0, 2500.0, 4000.0, 8000.0, 12000.0, 20000.0};
        f64 mel[10]{}, mel_rt[10]{}, bark[10]{}, bark_rt[10]{}, erb[10]{}, erb_rt[10]{};
        if (!aud::hz_to_mel(hz, mel).is_ok()) return 3;
        if (!aud::mel_to_hz(mel, mel_rt).is_ok()) return 3;
        if (!aud::hz_to_bark(hz, bark).is_ok()) return 3;
        if (!aud::bark_to_hz(bark, bark_rt).is_ok()) return 3;
        if (!aud::hz_to_erb(hz, erb).is_ok()) return 3;
        if (!aud::erb_to_hz(erb, erb_rt).is_ok()) return 3;

        const f64 phons[13] = {0.0, 1.0, 2.2, 12.0, 25.0, 40.0, 60.0, 75.0, 110.0, 120.0, 130.0, 144.0, 150.0};
        f64 s1[13]{}, s2[13]{};
        if (!aud::phon_to_sone(phons, false, s1).is_ok()) return 3;
        if (!aud::phon_to_sone(phons, true, s2).is_ok()) return 3;

        const f64 sones[12] = {0.0, 0.0005, 0.001, 0.05, 0.26, 1.0, 4.0, 10.0, 151.0, 337.6, 400.0, 1000.0};
        f64 p1[12]{}, p2[12]{};
        if (!aud::sone_to_phon(sones, false, p1).is_ok()) return 3;
        if (!aud::sone_to_phon(sones, true, p2).is_ok()) return 3;

        if (!write_bin(dir, "scale_hz.bin", hz, 10)) return 2;
        if (!write_bin(dir, "scale_mel.bin", mel, 10)) return 2;
        if (!write_bin(dir, "scale_mel_rt.bin", mel_rt, 10)) return 2;
        if (!write_bin(dir, "scale_bark.bin", bark, 10)) return 2;
        if (!write_bin(dir, "scale_bark_rt.bin", bark_rt, 10)) return 2;
        if (!write_bin(dir, "scale_erb.bin", erb, 10)) return 2;
        if (!write_bin(dir, "scale_erb_rt.bin", erb_rt, 10)) return 2;
        if (!write_bin(dir, "scale_phon.bin", phons, 13)) return 2;
        if (!write_bin(dir, "scale_sone_532_1.bin", s1, 13)) return 2;
        if (!write_bin(dir, "scale_sone_532_2.bin", s2, 13)) return 2;
        if (!write_bin(dir, "scale_sone_in.bin", sones, 12)) return 2;
        if (!write_bin(dir, "scale_phon_532_1.bin", p1, 12)) return 2;
        if (!write_bin(dir, "scale_phon_532_2.bin", p2, 12)) return 2;
    }

    // 2. Spectral descriptors
    {
        constexpr usize M = 16;
        f64 freqs[M]{}, s1[M]{}, s2[M]{};
        c64 c1[M]{}, c2[M]{};
        for (usize i = 0; i < M; ++i) {
            freqs[i] = as<f64>(i) * 125.0;
            const f64 x = as<f64>(i + 1);
            s1[i] = 0.25 + 2.0 * keel::exp(-0.15 * (x - 6.0) * (x - 6.0)) + 0.4 * keel::sin(0.7 * x) * keel::sin(0.7 * x);
            s2[i] = 0.30 + 1.7 * keel::exp(-0.12 * (x - 8.0) * (x - 8.0)) + 0.5 * keel::cos(0.5 * x) * keel::cos(0.5 * x);
            c1[i] = c64(s1[i] * keel::cos(0.3 * x), s1[i] * keel::sin(0.3 * x));
            c2[i] = c64(s2[i] * keel::cos(0.6 * x), -s2[i] * keel::sin(0.4 * x));
        }
        const f64 vals[13] = {
            aud::spectral_centroid(s1, freqs).value(),
            aud::spectral_spread(s1, freqs).value(),
            aud::spectral_skewness(s1, freqs).value(),
            aud::spectral_kurtosis(s1, freqs).value(),
            aud::spectral_rolloff_point(s1, freqs, 0.95).value(),
            aud::spectral_rolloff_point(s1, freqs, 0.50).value(),
            aud::spectral_decrease(s1).value(),
            aud::spectral_slope(s1, freqs).value(),
            aud::spectral_crest(s1).value(),
            aud::spectral_entropy(s1).value(),
            aud::spectral_flatness(s1).value(),
            aud::spectral_flux(s2, s1, 2.0).value(),
            aud::spectral_flux(s2, s1, 1.0).value(),
        };
        const f64 extra[4] = {
            aud::spectral_flux(s2, s1, kInf).value(),
            aud::spectral_flux(c2, c1, 2.0).value(),
            aud::spectral_flux(c2, c1, 1.0).value(),
            aud::spectral_flux(c2, c1, kInf).value(),
        };
        if (!write_bin(dir, "desc_freqs.bin", freqs, M)) return 2;
        if (!write_bin(dir, "desc_s1.bin", s1, M)) return 2;
        if (!write_bin(dir, "desc_s2.bin", s2, M)) return 2;
        if (!write_bin(dir, "desc_c1.bin", c1, M)) return 2;
        if (!write_bin(dir, "desc_c2.bin", c2, M)) return 2;
        if (!write_bin(dir, "desc_vals.bin", vals, 13)) return 2;
        if (!write_bin(dir, "desc_extra.bin", extra, 4)) return 2;
    }

    // 3. Features: Hamming, Mel filterbank, audio_delta
    {
        f64 ham[64]{};
        aud::hamming_periodic(ham);
        if (!write_bin(dir, "hamming_64.bin", ham, 64)) return 2;

        constexpr usize B = 12;
        constexpr usize NFFT = 128;
        constexpr usize H = NFFT / 2 + 1;
        Array<f64> mel_fb(B * H);
        Array<f64> mel_cf(B);
        if (!aud::mel_filterbank(16000.0, B, NFFT, MutMatRef<f64>(mel_fb.as_mut_ref(), B, H), mel_cf).is_ok()) return 3;
        if (!write_bin(dir, "mel_fb.bin", mel_fb.data(), mel_fb.size())) return 2;
        if (!write_bin(dir, "mel_cf.bin", mel_cf.data(), mel_cf.size())) return 2;

        f64 dx[32]{}, dy5[32]{}, dy9[32]{};
        for (usize i = 0; i < 32; ++i) {
            const f64 t = as<f64>(i);
            dx[i] = 0.1 * t * t - 0.7 * t + 2.0 * keel::sin(0.35 * t);
        }
        if (!aud::audio_delta(dx, 5, dy5).is_ok()) return 3;
        if (!aud::audio_delta(dx, 9, dy9).is_ok()) return 3;
        if (!write_bin(dir, "delta_x.bin", dx, 32)) return 2;
        if (!write_bin(dir, "delta_y5.bin", dy5, 32)) return 2;
        if (!write_bin(dir, "delta_y9.bin", dy9, 32)) return 2;
    }

    // 4. Cepstral / Slaney / Gammatone / MFCC / GTCC
    {
        f64 edges[42]{};
        if (!aud::slaney_mel_band_edges(edges).is_ok()) return 3;
        constexpr usize NFFT = 480;
        constexpr usize H = NFFT / 2 + 1;
        Array<f64> sfb(40 * H);
        if (!aud::slaney_mel_filterbank(16000.0, NFFT, edges, MutMatRef<f64>(sfb.as_mut_ref(), 40, H)).is_ok())
            return 3;
        if (!write_bin(dir, "slaney_edges.bin", edges, 42)) return 2;
        if (!write_bin(dir, "slaney_fb.bin", sfb.data(), sfb.size())) return 2;

        const f64 gt_fc[4] = {200.0, 600.0, 1500.0, 3500.0};
        Array<f64> gt_fb(4 * H), gt_fb_unnorm(4 * H);
        if (!aud::gammatone_filterbank(16000.0, gt_fc, NFFT, true, MutMatRef<f64>(gt_fb.as_mut_ref(), 4, H)).is_ok())
            return 3;
        if (!aud::gammatone_filterbank(16000.0, gt_fc, NFFT, false, MutMatRef<f64>(gt_fb_unnorm.as_mut_ref(), 4, H))
                 .is_ok())
            return 3;
        if (!write_bin(dir, "gt_fc.bin", gt_fc, 4)) return 2;
        if (!write_bin(dir, "gt_fb.bin", gt_fb.data(), gt_fb.size())) return 2;
        if (!write_bin(dir, "gt_fb_unnorm.bin", gt_fb_unnorm.data(), gt_fb_unnorm.size())) return 2;

        // Cepstral coefficients (8 bands x 5 frames, 4 coeffs)
        f64 cspec[40]{};
        for (usize f = 0; f < 5; ++f) {
            for (usize b = 0; b < 8; ++b) {
                cspec[b + f * 8] = 0.5 + as<f64>(b + 1) * (1.0 + 0.3 * as<f64>(f)) +
                                   0.4 * keel::cos(0.7 * as<f64>(b) + 0.5 * as<f64>(f));
            }
        }
        f64 c_log[20]{}, c_cbrt[20]{}, c_none[20]{};
        if (!aud::cepstral_coefficients(MatRef<f64>(cspec, 8, 5), 4, aud::CepstralRectification::Log,
                                        MutMatRef<f64>(c_log, 5, 4))
                 .is_ok())
            return 3;
        if (!aud::cepstral_coefficients(MatRef<f64>(cspec, 8, 5), 4, aud::CepstralRectification::CubicRoot,
                                        MutMatRef<f64>(c_cbrt, 5, 4))
                 .is_ok())
            return 3;
        if (!aud::cepstral_coefficients(MatRef<f64>(cspec, 8, 5), 4, aud::CepstralRectification::None,
                                        MutMatRef<f64>(c_none, 5, 4))
                 .is_ok())
            return 3;
        if (!write_bin(dir, "cep_spec.bin", cspec, 40)) return 2;
        if (!write_bin(dir, "cep_log.bin", c_log, 20)) return 2;
        if (!write_bin(dir, "cep_cbrt.bin", c_cbrt, 20)) return 2;
        if (!write_bin(dir, "cep_none.bin", c_none, 20)) return 2;

        const f32 cspec_f32[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 2.5f, 1.25f, 0.5f};
        f32 c_log_f32[6]{};
        if (!aud::cepstral_coefficients(MatRef<f32>(cspec_f32, 4, 2), 3, aud::CepstralRectification::Log,
                                        MutMatRef<f32>(c_log_f32, 2, 3))
                 .is_ok())
            return 3;
        if (!write_bin(dir, "cep_spec_f32.bin", cspec_f32, 8)) return 2;
        if (!write_bin(dir, "cep_log_f32.bin", c_log_f32, 6)) return 2;

        // MFCC & GTCC on 16 kHz signal
        constexpr f64 kFs = 16000.0;
        constexpr usize kN = 4000;
        Array<f64> sig(kN);
        for (usize i = 0; i < kN; ++i) {
            const f64 t = as<f64>(i) / kFs;
            sig[i] = 0.6 * keel::sin(kTau * 440.0 * t) + 0.3 * keel::sin(kTau * 880.0 * t) +
                     0.15 * keel::cos(kTau * 1320.0 * t);
        }
        const usize nf = aud::audio_frame_count(kN, kFs, 0.03, 0.02);
        constexpr usize kNC = 13;
        constexpr usize kCols = kNC + 1;
        Array<f64> mc(nf * kCols), md(nf * kCols), mdd(nf * kCols);
        Array<f64> gc(nf * kCols), gd(nf * kCols), gdd(nf * kCols);
        if (!aud::mfcc(sig, kFs, kNC, MutMatRef<f64>(mc.as_mut_ref(), nf, kCols),
                       MutMatRef<f64>(md.as_mut_ref(), nf, kCols), MutMatRef<f64>(mdd.as_mut_ref(), nf, kCols))
                 .is_ok())
            return 3;
        if (!aud::gtcc(sig, kFs, kNC, MutMatRef<f64>(gc.as_mut_ref(), nf, kCols),
                       MutMatRef<f64>(gd.as_mut_ref(), nf, kCols), MutMatRef<f64>(gdd.as_mut_ref(), nf, kCols))
                 .is_ok())
            return 3;
        if (!write_bin(dir, "sig_16k.bin", sig.data(), sig.size())) return 2;
        if (!write_bin(dir, "mfcc_c.bin", mc.data(), mc.size())) return 2;
        if (!write_bin(dir, "mfcc_d.bin", md.data(), md.size())) return 2;
        if (!write_bin(dir, "mfcc_dd.bin", mdd.data(), mdd.size())) return 2;
        if (!write_bin(dir, "gtcc_c.bin", gc.data(), gc.size())) return 2;
        if (!write_bin(dir, "gtcc_d.bin", gd.data(), gd.size())) return 2;
        if (!write_bin(dir, "gtcc_dd.bin", gdd.data(), gdd.size())) return 2;
    }

    // 5. Pitch & Harmonic Ratio on 8 kHz harmonic tone
    {
        constexpr f64 kFs = 8000.0;
        constexpr usize kN = 1600;
        constexpr f64 kF0 = 200.0;
        Array<f64> tone(kN);
        for (usize i = 0; i < kN; ++i) {
            const f64 t = as<f64>(i) / kFs;
            tone[i] = 1.0 * keel::sin(kTau * kF0 * t) + 0.5 * keel::sin(kTau * 2.0 * kF0 * t) +
                      0.3 * keel::sin(kTau * 3.0 * kF0 * t) + 0.2 * keel::sin(kTau * 4.0 * kF0 * t);
        }
        const usize np = aud::audio_frame_count(kN, kFs, 0.052, 0.042);
        Array<f64> p_ncf(np), p_cep(np), p_pef(np), p_lhs(np), p_srh(np);
        if (!aud::pitch(tone, kFs, {50.0, 400.0, aud::PitchMethod::Ncf}, p_ncf).is_ok()) return 3;
        if (!aud::pitch(tone, kFs, {50.0, 400.0, aud::PitchMethod::Cep}, p_cep).is_ok()) return 3;
        if (!aud::pitch(tone, kFs, {50.0, 400.0, aud::PitchMethod::Pef}, p_pef).is_ok()) return 3;
        if (!aud::pitch(tone, kFs, {50.0, 400.0, aud::PitchMethod::Lhs}, p_lhs).is_ok()) return 3;
        if (!aud::pitch(tone, kFs, {50.0, 400.0, aud::PitchMethod::Srh}, p_srh).is_ok()) return 3;

        const usize nhr = aud::audio_frame_count(kN, kFs, 0.03, 0.02);
        Array<f64> hr(nhr);
        if (!aud::harmonic_ratio(tone, kFs, hr).is_ok()) return 3;

        if (!write_bin(dir, "sig_8k.bin", tone.data(), tone.size())) return 2;
        if (!write_bin(dir, "pitch_ncf.bin", p_ncf.data(), p_ncf.size())) return 2;
        if (!write_bin(dir, "pitch_cep.bin", p_cep.data(), p_cep.size())) return 2;
        if (!write_bin(dir, "pitch_pef.bin", p_pef.data(), p_pef.size())) return 2;
        if (!write_bin(dir, "pitch_lhs.bin", p_lhs.data(), p_lhs.size())) return 2;
        if (!write_bin(dir, "pitch_srh.bin", p_srh.data(), p_srh.size())) return 2;
        if (!write_bin(dir, "hr_8k.bin", hr.data(), hr.size())) return 2;
    }

    return 0;
}

void test_batch_stft_and_mel() {
    constexpr f64 kFs = 8000.0;
    constexpr usize kN = 800;
    Array<f64> sig(kN, 0.0);
    for (usize i = 0; i < kN; ++i) {
        sig[i] = keel::sin(kTau * 440.0 * as<f64>(i) / kFs);
    }
    const usize nf = aud::audio_frame_count(kN, kFs, 0.03, 0.02);
    Array<f64> ms(16u * nf, 0.0), mf(16u, 0.0), mt(nf, 0.0);
    CHECK(aud::mel_spectrogram(sig.as_ref(), kFs, 16u,
                               MutMatRef<f64>(ms.as_mut_ref(), 16u, nf),
                               mf.as_mut_ref(), mt.as_mut_ref())
              .is_ok());
    CHECK(mf[15] > mf[0] && mt[nf - 1u] > 0.0);

    Array<f64> win(128u, 1.0);
    auto st = aud::descriptor_stft(MatRef<f64>(sig.as_ref(), kN, 1u), kFs, win.as_ref(), 64u, 128u,
                                   0.0, 4000.0, false);
    CHECK(st.is_ok());
    CHECK(st->num_bins == 65u && st->num_frames > 1u);

    Array<f64> flux(st->num_frames, 0.0);
    CHECK(aud::spectral_flux_batch(st->x.as_ref(), st->num_bins, st->num_frames, 1u, 2.0, {},
                                   MutMatRef<f64>(flux.as_mut_ref(), st->num_frames, 1u))
              .is_ok());
    CHECK(flux[0] == 0.0);

    Array<f64> dm_out(16u * nf, 0.0);
    CHECK(aud::audio_delta_batch(MatRef<f64>(ms.as_ref(), nf, 16u), 5u, {},
                                 MutMatRef<f64>(dm_out.as_mut_ref(), nf, 16u))
              .is_ok());

    Array<f64> cen_out(st->num_frames, 0.0);
    Array<f32> cen_f32(st->num_frames, 0.0f);
    Array<f64> ent_out(st->num_frames, 0.0);
    Array<f64> rof_out(st->num_frames, 0.0);
    CHECK(aud::spectral_freq_descriptor_batch(
              aud::SpectralFreqMetric::Centroid, st->x.as_ref(), st->num_bins, st->num_frames, 1u,
              st->f.as_ref(), MutMatRef<f64>(cen_out.as_mut_ref(), st->num_frames, 1u))
              .is_ok());
    CHECK(aud::spectral_freq_descriptor_batch(
              aud::SpectralFreqMetric::Centroid, st->x.as_ref(), st->num_bins, st->num_frames, 1u,
              st->f.as_ref(), MutMatRef<f32>(cen_f32.as_mut_ref(), st->num_frames, 1u))
              .is_ok());
    CHECK(aud::spectral_mag_descriptor_batch(
              aud::SpectralMagMetric::Entropy, st->x.as_ref(), st->num_bins, st->num_frames, 1u,
              MutMatRef<f64>(ent_out.as_mut_ref(), st->num_frames, 1u))
              .is_ok());
    CHECK(aud::spectral_rolloff_point_batch(
              st->x.as_ref(), st->num_bins, st->num_frames, 1u, st->f.as_ref(), 0.95,
              MutMatRef<f64>(rof_out.as_mut_ref(), st->num_frames, 1u))
              .is_ok());
    CHECK_NEAR(cen_out[0], as<f64>(cen_f32[0]), 1e-4);
    CHECK(ent_out[0] >= 0.0 && rof_out[0] >= 0.0);

    // Paged 3-D cepstral_coefficients (f64 & f32) matches per-page 2-D calls
    const usize n_bands = 8u, n_fr = 4u, n_pg = 2u, n_cc = 5u;
    Array<f64> vol_in(n_bands * n_fr * n_pg, 1.0);
    for (usize i = 0u; i < vol_in.size(); ++i) vol_in[i] = 0.5 + as<f64>(i % 7u);
    Array<f64> vol_out(n_fr * n_cc * n_pg, 0.0), page0_ref(n_fr * n_cc, 0.0);
    CHECK(aud::cepstral_coefficients(
              VolRef<f64>(vol_in.as_ref(), n_bands, n_fr, n_pg), n_cc,
              MutVolRef<f64>(vol_out.as_mut_ref(), n_fr, n_cc, n_pg))
              .is_ok());
    CHECK(aud::cepstral_coefficients(
              MatRef<f64>(ArrayRef<f64>(vol_in.data(), n_bands * n_fr), n_bands, n_fr), n_cc,
              MutMatRef<f64>(page0_ref.as_mut_ref(), n_fr, n_cc))
              .is_ok());
    for (usize i = 0u; i < n_fr * n_cc; ++i) {
        CHECK_NEAR(vol_out[i], page0_ref[i], 1e-12);
    }
    Array<f32> vol_in_f32(n_bands * n_fr * n_pg, 1.0f), vol_out_f32(n_fr * n_cc * n_pg, 0.0f);
    CHECK(aud::cepstral_coefficients(
              VolRef<f32>(vol_in_f32.as_ref(), n_bands, n_fr, n_pg), n_cc,
              MutVolRef<f32>(vol_out_f32.as_mut_ref(), n_fr, n_cc, n_pg))
              .is_ok());
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && StringRef(argv[1]) == "--dump-ref") {
        return dump_reference(StringRef(argv[2]));
    }

    test_scales();
    test_descriptors();
    test_features();
    test_cepstral_mfcc_gtcc();
    test_pitch_and_harmonic_ratio();
    test_units_layouts_and_mixdown();
    test_weighting_and_ebu_r128();
    test_f32_overloads();
    test_batch_stft_and_mel();

    if (g_failures == 0) {
        keel::println("ALL stem::audio TESTS PASSED");
        return 0;
    }
    keel::eprintln("TOTAL FAILURES: %d", g_failures);
    return 1;
}
