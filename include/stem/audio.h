#pragma once

#include "keel/array.h"
#include "keel/complex.h"
#include "keel/core.h"
#include "keel/error.h"
#include "keel/md_ref.h"
#include "keel/memory.h"
#include "keel/ref.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace stem::audio {

using keel::Allocator;
using keel::Array;
using keel::ArrayRef;
using keel::c32;
using keel::c64;
using keel::Error;
using keel::f32;
using keel::f64;
using keel::Limits;
using keel::MatRef;
using keel::MutArrayRef;
using keel::MutMatRef;
using keel::Result;
using keel::StaticArray;
using keel::u32;
using keel::u64;
using keel::u8;
using keel::usize;

namespace detail {
template <typename T>
struct NonDeducedImpl {
    using Type = T;
};
template <typename T>
using NonDeduced = typename NonDeducedImpl<T>::Type;
} // namespace detail

// ============================================================================
// Perceptual Frequency & Loudness Scales (f64 & f32)
// ============================================================================

enum class MelStyle : u8 {
    Oshaughnessy = 0,
    Slaney,
};

[[nodiscard]] f64 hz_to_mel(f64 hz) noexcept;
[[nodiscard]] f64 mel_to_hz(f64 mel) noexcept;
[[nodiscard]] f32 hz_to_mel(f32 hz) noexcept;
[[nodiscard]] f32 mel_to_hz(f32 mel) noexcept;
[[nodiscard]] f64 hz_to_mel(f64 hz, MelStyle style) noexcept;
[[nodiscard]] f64 mel_to_hz(f64 mel, MelStyle style) noexcept;
[[nodiscard]] f32 hz_to_mel(f32 hz, MelStyle style) noexcept;
[[nodiscard]] f32 mel_to_hz(f32 mel, MelStyle style) noexcept;

[[nodiscard]] f64 hz_to_bark(f64 hz) noexcept;
[[nodiscard]] f64 bark_to_hz(f64 bark) noexcept;
[[nodiscard]] f32 hz_to_bark(f32 hz) noexcept;
[[nodiscard]] f32 bark_to_hz(f32 bark) noexcept;

[[nodiscard]] f64 hz_to_erb(f64 hz) noexcept;
[[nodiscard]] f64 erb_to_hz(f64 erb) noexcept;
[[nodiscard]] f32 hz_to_erb(f32 hz) noexcept;
[[nodiscard]] f32 erb_to_hz(f32 erb) noexcept;

// ISO 532-1 (default, iso532_2 == false) and ISO 532-2 (Table 5 PCHIP + bisection).
[[nodiscard]] Result<f64> phon_to_sone(f64 phon, bool iso532_2 = false,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<f64> sone_to_phon(f64 sone, bool iso532_2 = false,
                                       Allocator* alloc = nullptr);
[[nodiscard]] Result<f32> phon_to_sone_f32(f32 phon, bool iso532_2 = false,
                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<f32> sone_to_phon_f32(f32 sone, bool iso532_2 = false,
                                           Allocator* alloc = nullptr);

// Batch conversions (`out.size() >= in.size()`, safe on overlapping slices).
[[nodiscard]] Error hz_to_mel(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error mel_to_hz(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error hz_to_mel(ArrayRef<f64> in, MelStyle style, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error mel_to_hz(ArrayRef<f64> in, MelStyle style, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error hz_to_bark(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error bark_to_hz(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error hz_to_erb(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error erb_to_hz(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error hz_to_mel(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error mel_to_hz(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error hz_to_mel(ArrayRef<f32> in, MelStyle style, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error mel_to_hz(ArrayRef<f32> in, MelStyle style, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error quantize_midi_control_values(ArrayRef<f64> in, bool rawmidi,
                                               MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error hz_to_bark(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error bark_to_hz(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error hz_to_erb(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error erb_to_hz(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;

[[nodiscard]] Error phon_to_sone(ArrayRef<f64> in, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error phon_to_sone(ArrayRef<f64> in, bool iso532_2, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error sone_to_phon(ArrayRef<f64> in, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error sone_to_phon(ArrayRef<f64> in, bool iso532_2, MutArrayRef<f64> out,
                                 Allocator* alloc = nullptr);

[[nodiscard]] Error phon_to_sone(ArrayRef<f32> in, MutArrayRef<f32> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error phon_to_sone(ArrayRef<f32> in, bool iso532_2, MutArrayRef<f32> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error sone_to_phon(ArrayRef<f32> in, MutArrayRef<f32> out,
                                 Allocator* alloc = nullptr);
[[nodiscard]] Error sone_to_phon(ArrayRef<f32> in, bool iso532_2, MutArrayRef<f32> out,
                                 Allocator* alloc = nullptr);

// ============================================================================
// Decibel, Gain & MIDI / Musical Pitch Units (f64 & f32)
// ============================================================================

inline constexpr f64 kDefaultFloorDb = -140.0;
inline constexpr f32 kDefaultFloorDbF32 = -140.0f;

[[nodiscard]] f64 amp_to_db(f64 amp, f64 floor_db = kDefaultFloorDb) noexcept;
[[nodiscard]] f64 db_to_amp(f64 db) noexcept;
[[nodiscard]] f64 power_to_db(f64 power, f64 floor_db = kDefaultFloorDb) noexcept;
[[nodiscard]] f64 db_to_power(f64 db) noexcept;

[[nodiscard]] f32 amp_to_db(f32 amp, f32 floor_db = kDefaultFloorDbF32) noexcept;
[[nodiscard]] f32 db_to_amp(f32 db) noexcept;
[[nodiscard]] f32 power_to_db(f32 power, f32 floor_db = kDefaultFloorDbF32) noexcept;
[[nodiscard]] f32 db_to_power(f32 db) noexcept;

[[nodiscard]] Error amp_to_db(ArrayRef<f64> in, MutArrayRef<f64> out,
                              f64 floor_db = kDefaultFloorDb) noexcept;
[[nodiscard]] Error db_to_amp(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error power_to_db(ArrayRef<f64> in, MutArrayRef<f64> out,
                                f64 floor_db = kDefaultFloorDb) noexcept;
[[nodiscard]] Error db_to_power(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;

[[nodiscard]] Error amp_to_db(ArrayRef<f32> in, MutArrayRef<f32> out,
                              f32 floor_db = kDefaultFloorDbF32) noexcept;
[[nodiscard]] Error db_to_amp(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;
[[nodiscard]] Error power_to_db(ArrayRef<f32> in, MutArrayRef<f32> out,
                                f32 floor_db = kDefaultFloorDbF32) noexcept;
[[nodiscard]] Error db_to_power(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;

// Equal-temperament MIDI note <-> Hz (`midi = 69 + 12 * log2(hz / a4_hz)`).
[[nodiscard]] f64 hz_to_midi(f64 hz, f64 a4_hz = 440.0) noexcept;
[[nodiscard]] f64 midi_to_hz(f64 midi, f64 a4_hz = 440.0) noexcept;
[[nodiscard]] f32 hz_to_midi(f32 hz, f32 a4_hz = 440.0f) noexcept;
[[nodiscard]] f32 midi_to_hz(f32 midi, f32 a4_hz = 440.0f) noexcept;

[[nodiscard]] Error hz_to_midi(ArrayRef<f64> in, MutArrayRef<f64> out, f64 a4_hz = 440.0) noexcept;
[[nodiscard]] Error midi_to_hz(ArrayRef<f64> in, MutArrayRef<f64> out, f64 a4_hz = 440.0) noexcept;
[[nodiscard]] Error hz_to_midi(ArrayRef<f32> in, MutArrayRef<f32> out, f32 a4_hz = 440.0f) noexcept;
[[nodiscard]] Error midi_to_hz(ArrayRef<f32> in, MutArrayRef<f32> out, f32 a4_hz = 440.0f) noexcept;

// ============================================================================
// Spectral Shape Descriptors (Single Spectrum Frame, f64 & f32)
// ============================================================================

[[nodiscard]] Result<f64> spectral_centroid(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept;
[[nodiscard]] Result<f64> spectral_spread(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept;
[[nodiscard]] Result<f64> spectral_skewness(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept;
[[nodiscard]] Result<f64> spectral_kurtosis(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept;
[[nodiscard]] Result<f64> spectral_rolloff_point(ArrayRef<f64> spectrum, ArrayRef<f64> freqs,
                                                 f64 percentile = 0.95) noexcept;
[[nodiscard]] Result<f64> spectral_decrease(ArrayRef<f64> spectrum) noexcept;
[[nodiscard]] Result<f64> spectral_slope(ArrayRef<f64> spectrum, ArrayRef<f64> freqs) noexcept;
[[nodiscard]] Result<f64> spectral_crest(ArrayRef<f64> spectrum) noexcept;
[[nodiscard]] Result<f64> spectral_entropy(ArrayRef<f64> spectrum) noexcept;
[[nodiscard]] Result<f64> spectral_flatness(ArrayRef<f64> spectrum) noexcept;
[[nodiscard]] Result<f64> spectral_flux(ArrayRef<f64> current, ArrayRef<f64> previous,
                                        f64 norm_p = 2.0) noexcept;
[[nodiscard]] Result<f64> spectral_flux(ArrayRef<c64> current, ArrayRef<c64> previous,
                                        f64 norm_p = 2.0) noexcept;

namespace detail {
[[nodiscard]] Result<f32> spectral_centroid_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept;
[[nodiscard]] Result<f32> spectral_spread_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept;
[[nodiscard]] Result<f32> spectral_skewness_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept;
[[nodiscard]] Result<f32> spectral_kurtosis_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept;
[[nodiscard]] Result<f32> spectral_rolloff_point_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs,
                                                     f32 percentile) noexcept;
[[nodiscard]] Result<f32> spectral_decrease_f32(ArrayRef<f32> spectrum) noexcept;
[[nodiscard]] Result<f32> spectral_slope_f32(ArrayRef<f32> spectrum, ArrayRef<f32> freqs) noexcept;
[[nodiscard]] Result<f32> spectral_crest_f32(ArrayRef<f32> spectrum) noexcept;
[[nodiscard]] Result<f32> spectral_entropy_f32(ArrayRef<f32> spectrum) noexcept;
[[nodiscard]] Result<f32> spectral_flatness_f32(ArrayRef<f32> spectrum) noexcept;
[[nodiscard]] Result<f32> spectral_flux_f32(ArrayRef<f32> current, ArrayRef<f32> previous,
                                            f32 norm_p) noexcept;
[[nodiscard]] Result<f32> spectral_flux_c32(ArrayRef<c32> current, ArrayRef<c32> previous,
                                            f32 norm_p) noexcept;
} // namespace detail

template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_centroid(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                   detail::NonDeduced<ArrayRef<S>> freqs) noexcept {
    return detail::spectral_centroid_f32(spectrum, freqs);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_spread(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                 detail::NonDeduced<ArrayRef<S>> freqs) noexcept {
    return detail::spectral_spread_f32(spectrum, freqs);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_skewness(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                   detail::NonDeduced<ArrayRef<S>> freqs) noexcept {
    return detail::spectral_skewness_f32(spectrum, freqs);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_kurtosis(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                   detail::NonDeduced<ArrayRef<S>> freqs) noexcept {
    return detail::spectral_kurtosis_f32(spectrum, freqs);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_rolloff_point(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                        detail::NonDeduced<ArrayRef<S>> freqs,
                                                        f32 percentile = 0.95f) noexcept {
    return detail::spectral_rolloff_point_f32(spectrum, freqs, percentile);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_decrease(
    detail::NonDeduced<ArrayRef<S>> spectrum) noexcept {
    return detail::spectral_decrease_f32(spectrum);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_slope(detail::NonDeduced<ArrayRef<S>> spectrum,
                                                detail::NonDeduced<ArrayRef<S>> freqs) noexcept {
    return detail::spectral_slope_f32(spectrum, freqs);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_crest(
    detail::NonDeduced<ArrayRef<S>> spectrum) noexcept {
    return detail::spectral_crest_f32(spectrum);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_entropy(
    detail::NonDeduced<ArrayRef<S>> spectrum) noexcept {
    return detail::spectral_entropy_f32(spectrum);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_flatness(
    detail::NonDeduced<ArrayRef<S>> spectrum) noexcept {
    return detail::spectral_flatness_f32(spectrum);
}
template <typename S = f32>
    requires keel::IsSame<S, f32>
[[nodiscard]] inline Result<f32> spectral_flux(detail::NonDeduced<ArrayRef<S>> current,
                                               detail::NonDeduced<ArrayRef<S>> previous,
                                               f32 norm_p = 2.0f) noexcept {
    return detail::spectral_flux_f32(current, previous, norm_p);
}
template <typename C = c32>
    requires keel::IsSame<C, c32>
[[nodiscard]] inline Result<f32> spectral_flux(detail::NonDeduced<ArrayRef<C>> current,
                                               detail::NonDeduced<ArrayRef<C>> previous,
                                               f32 norm_p = 2.0f) noexcept {
    return detail::spectral_flux_c32(current, previous, norm_p);
}

// ============================================================================
// Mel Filterbank & Regression Delta (f64 & f32)
// ============================================================================

// Periodic Hamming window: w[n] = 0.54 - 0.46 * cos(2*pi*n / N).
void hamming_periodic(MutArrayRef<f64> out) noexcept;
void hamming_periodic(MutArrayRef<f32> out) noexcept;

// Bandwidth-normalized triangular Mel filterbank (Davis & Mermelstein, O'Shaughnessy Mel).
// Writes `num_bands x (fft_len/2 + 1)` column-major weights into `fb`
// and `num_bands` band center frequencies (Hz) into `center_freqs_hz`.
[[nodiscard]] Error mel_filterbank(f64 sample_rate, usize num_bands, usize fft_len,
                                   MutMatRef<f64> fb, MutArrayRef<f64> center_freqs_hz) noexcept;
[[nodiscard]] Error mel_filterbank(f32 sample_rate, usize num_bands, usize fft_len,
                                   MutMatRef<f32> fb, MutArrayRef<f32> center_freqs_hz) noexcept;

// Furui causal regression delta filter along a single 1D channel `x`.
// Requires `window_length >= 3` and odd, `y.size() >= x.size()`.
// Optional initial state `zi` (length >= window_length - 1, or empty for zero state)
// and optional final state `zf` (length >= window_length - 1, or empty).
[[nodiscard]] Error audio_delta(ArrayRef<f64> x, usize window_length, MutArrayRef<f64> y,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error audio_delta(ArrayRef<f64> x, usize window_length, ArrayRef<f64> zi,
                                MutArrayRef<f64> y, MutArrayRef<f64> zf = {},
                                Allocator* alloc = nullptr);

[[nodiscard]] Error audio_delta(ArrayRef<f32> x, usize window_length, MutArrayRef<f32> y,
                                Allocator* alloc = nullptr);
[[nodiscard]] Error audio_delta(ArrayRef<f32> x, usize window_length, ArrayRef<f32> zi,
                                MutArrayRef<f32> y, MutArrayRef<f32> zf = {},
                                Allocator* alloc = nullptr);

// Multi-channel Furui causal regression delta (`x` is `rows x cols` column-major).
// `zi` may be empty (zero state), length `window_length - 1` (broadcast to all channels),
// or length `(window_length - 1) * cols`. `zf` may be empty or `(window_length - 1) x cols`.
[[nodiscard]] Error audio_delta_batch(MatRef<f64> x, usize window_length, ArrayRef<f64> zi,
                                      MutMatRef<f64> y, MutMatRef<f64> zf = {},
                                      Allocator* alloc = nullptr);

// Complete Mel power spectrogram (30 ms periodic Hamming window, 20 ms overlap, power-normalized).
// `s_out` is `num_bands x num_frames` column-major, `f_out` length `num_bands`, `t_out` length `num_frames`.
[[nodiscard]] Error mel_spectrogram(ArrayRef<f64> x, f64 sample_rate, usize num_bands,
                                    MutMatRef<f64> s_out, MutArrayRef<f64> f_out,
                                    MutArrayRef<f64> t_out, Allocator* alloc = nullptr);

enum class MelSpectrumType : u8 {
    Power = 0,
    Magnitude,
};

enum class FilterBankNorm : u8 {
    Bandwidth = 0,
    Area,
    None,
};

enum class FilterBankDomain : u8 {
    Linear = 0,
    Warped,
};

struct MelSpectrogramOptions {
    ArrayRef<f64> window = {};
    usize overlap = Limits<usize>::kMax;
    usize fft_len = 0;
    usize num_bands = 32;
    MelStyle mel_style = MelStyle::Oshaughnessy;
    MelSpectrumType spectrum_type = MelSpectrumType::Power;
    FilterBankNorm fb_norm = FilterBankNorm::Bandwidth;
    FilterBankDomain fb_domain = FilterBankDomain::Linear;
    f64 freq_lo = 0.0;
    f64 freq_hi = -1.0;
    bool apply_log = false;
    bool window_norm = true;
};

[[nodiscard]] Error mel_spectrogram_batch(MatRef<f64> x, f64 sample_rate,
                                          const MelSpectrogramOptions& opts,
                                          keel::MutVolRef<f64> s_out, MutArrayRef<f64> f_out,
                                          MutArrayRef<f64> t_out, Allocator* alloc = nullptr);

struct AudioDescriptorStftResult {
    Array<f64> x; // num_bins x (num_frames * num_channels) column-major
    Array<f64> f; // num_bins
    usize num_bins = 0;
    usize num_frames = 0;
    usize num_channels = 0;

    AudioDescriptorStftResult() noexcept = default;
    explicit AudioDescriptorStftResult(Allocator* alloc) noexcept : x(alloc), f(alloc) {}
    AudioDescriptorStftResult(Array<f64> x_in, Array<f64> f_in, usize nb, usize nf,
                              usize nc) noexcept
        : x(keel::move(x_in)),
          f(keel::move(f_in)),
          num_bins(nb),
          num_frames(nf),
          num_channels(nc) {}
};

// Multi-channel one-sided STFT power/magnitude spectrum for spectral descriptors over `[range_lo, range_hi]`.
[[nodiscard]] Result<AudioDescriptorStftResult> descriptor_stft(
    MatRef<f64> x, f64 sample_rate, ArrayRef<f64> window, usize overlap, usize nfft, f64 range_lo,
    f64 range_hi, bool magnitude, Allocator* alloc = nullptr);

// Multi-frame, multi-channel spectral flux (`x` has `num_bins * num_frames * num_channels` elements,
// `flux_out` is `num_frames x num_channels`, optional `init_cond` & `final_cond` are `num_bins x num_channels`).
[[nodiscard]] Error spectral_flux_batch(ArrayRef<f64> x, usize num_bins, usize num_frames,
                                        usize num_channels, f64 norm_p, ArrayRef<f64> init_cond,
                                        MutMatRef<f64> flux_out,
                                        MutMatRef<f64> final_cond = {}) noexcept;
[[nodiscard]] Error spectral_flux_batch(ArrayRef<c64> x, usize num_bins, usize num_frames,
                                        usize num_channels, f64 norm_p, ArrayRef<f64> init_cond,
                                        MutMatRef<f64> flux_out,
                                        MutMatRef<f64> final_cond = {}) noexcept;

enum class SpectralFreqMetric : u8 {
    Centroid = 0,
    Spread,
    Slope,
    Kurtosis,
    Skewness,
};

enum class SpectralMagMetric : u8 {
    Decrease = 0,
    Crest,
    Entropy,
    Flatness,
};

[[nodiscard]] Error spectral_freq_descriptor_batch(
    SpectralFreqMetric metric, ArrayRef<f64> x, usize num_bins, usize num_frames,
    usize num_channels, ArrayRef<f64> freqs, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error spectral_freq_descriptor_batch(
    SpectralFreqMetric metric, ArrayRef<f64> x, usize num_bins, usize num_frames,
    usize num_channels, ArrayRef<f64> freqs, MutMatRef<f32> out) noexcept;

[[nodiscard]] Error spectral_mag_descriptor_batch(
    SpectralMagMetric metric, ArrayRef<f64> x, usize num_bins, usize num_frames,
    usize num_channels, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error spectral_mag_descriptor_batch(
    SpectralMagMetric metric, ArrayRef<f64> x, usize num_bins, usize num_frames,
    usize num_channels, MutMatRef<f32> out) noexcept;

[[nodiscard]] Error spectral_rolloff_point_batch(
    ArrayRef<f64> x, usize num_bins, usize num_frames, usize num_channels,
    ArrayRef<f64> freqs, f64 percentile, MutMatRef<f64> out) noexcept;
[[nodiscard]] Error spectral_rolloff_point_batch(
    ArrayRef<f64> x, usize num_bins, usize num_frames, usize num_channels,
    ArrayRef<f64> freqs, f64 percentile, MutMatRef<f32> out) noexcept;

// ============================================================================
// Framing, Cepstral Coefficients, Gammatone Filterbank, MFCC & GTCC (f64 & f32)
// ============================================================================

enum class CepstralRectification : u8 {
    Log = 0,
    CubicRoot,
    None,
};

// Number of overlapping frames for a signal of `num_samples` at `sample_rate`,
// using window length `round(sample_rate * win_sec)` and overlap `round(sample_rate * overlap_sec)`.
[[nodiscard]] usize audio_frame_count(usize num_samples, f64 sample_rate, f64 win_sec,
                                      f64 overlap_sec) noexcept;

// Slaney Mel band edges (typically 42 entries: first 13 linear, remainder log-spaced; requires `edges.size() >= 3`).
[[nodiscard]] Error slaney_mel_band_edges(MutArrayRef<f64> edges) noexcept;
[[nodiscard]] Error slaney_mel_band_edges(MutArrayRef<f32> edges) noexcept;

// Bandwidth-normalized triangular Slaney Mel filterbank on the one-sided FFT grid `H = fft_len / 2 + 1`.
// Requires `edges.size() >= 3` and `fb` of shape `(edges.size() - 2) x H` (column-major `num_bands x H`).
[[nodiscard]] Error slaney_mel_filterbank(f64 sample_rate, usize fft_len, ArrayRef<f64> edges,
                                          MutMatRef<f64> fb) noexcept;
[[nodiscard]] Error slaney_mel_filterbank(f32 sample_rate, usize fft_len, ArrayRef<f32> edges,
                                          MutMatRef<f32> fb) noexcept;

// Patterson-Holdsworth 4th-order gammatone filterbank magnitude response (Slaney 1993)
// on the one-sided FFT grid `H = fft_len / 2 + 1`.
// Writes `center_freqs_hz.size() x H` column-major (`num_bands x H`) magnitudes into `fb`.
// When `bandwidth_normalize == true` (default), scales each band `i` by `2 / BW[i]`.
[[nodiscard]] Error gammatone_filterbank(f64 sample_rate, ArrayRef<f64> center_freqs_hz,
                                         usize fft_len, MutMatRef<f64> fb) noexcept;
[[nodiscard]] Error gammatone_filterbank(f64 sample_rate, ArrayRef<f64> center_freqs_hz,
                                         usize fft_len, bool bandwidth_normalize,
                                         MutMatRef<f64> fb) noexcept;
[[nodiscard]] Error gammatone_filterbank(f32 sample_rate, ArrayRef<f32> center_freqs_hz,
                                         usize fft_len, MutMatRef<f32> fb) noexcept;
[[nodiscard]] Error gammatone_filterbank(f32 sample_rate, ArrayRef<f32> center_freqs_hz,
                                         usize fft_len, bool bandwidth_normalize,
                                         MutMatRef<f32> fb) noexcept;

// Unitary DCT-II cepstral coefficients of a spectrogram matrix.
// `spectra` is `num_bands x num_frames` column-major (`num_bands` contiguous per frame).
// Writes `num_frames x num_coeffs` column-major coefficients into `coeffs`.
[[nodiscard]] Error cepstral_coefficients(MatRef<f64> spectra, usize num_coeffs,
                                          MutMatRef<f64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Error cepstral_coefficients(MatRef<f64> spectra, usize num_coeffs,
                                          CepstralRectification rect, MutMatRef<f64> coeffs,
                                          Allocator* alloc = nullptr);

[[nodiscard]] Error cepstral_coefficients(MatRef<f32> spectra, usize num_coeffs,
                                          MutMatRef<f32> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Error cepstral_coefficients(MatRef<f32> spectra, usize num_coeffs,
                                          CepstralRectification rect, MutMatRef<f32> coeffs,
                                          Allocator* alloc = nullptr);

// Paged 3-D volume overloads (`spectra` is `num_bands x num_frames x num_pages`,
// `coeffs` is `num_frames x num_coeffs x num_pages`, building DCT-II basis once).
[[nodiscard]] Error cepstral_coefficients(keel::VolRef<f64> spectra, usize num_coeffs,
                                          keel::MutVolRef<f64> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Error cepstral_coefficients(keel::VolRef<f64> spectra, usize num_coeffs,
                                          CepstralRectification rect, keel::MutVolRef<f64> coeffs,
                                          Allocator* alloc = nullptr);

[[nodiscard]] Error cepstral_coefficients(keel::VolRef<f32> spectra, usize num_coeffs,
                                          keel::MutVolRef<f32> coeffs, Allocator* alloc = nullptr);
[[nodiscard]] Error cepstral_coefficients(keel::VolRef<f32> spectra, usize num_coeffs,
                                          CepstralRectification rect, keel::MutVolRef<f32> coeffs,
                                          Allocator* alloc = nullptr);

// Standard MFCC pipeline (30 ms periodic Hamming window, 20 ms overlap, 40-band Slaney Mel filterbank).
// Let `num_frames = audio_frame_count(x.size(), sample_rate, 0.03, 0.02)`.
// Writes `num_frames x (num_coeffs + 1)` column-major `[logE, c1..cN]` into `coeffs`,
// and optionally 9-point Furui `delta` and `delta_delta` (same shape).
[[nodiscard]] Error mfcc(ArrayRef<f64> x, f64 sample_rate, usize num_coeffs, MutMatRef<f64> coeffs,
                         MutMatRef<f64> delta = {}, MutMatRef<f64> delta_delta = {},
                         Allocator* alloc = nullptr);
[[nodiscard]] Error mfcc(ArrayRef<f32> x, f32 sample_rate, usize num_coeffs, MutMatRef<f32> coeffs,
                         MutMatRef<f32> delta = {}, MutMatRef<f32> delta_delta = {},
                         Allocator* alloc = nullptr);

// Gammatone cepstral coefficients (30 ms periodic Hamming window, 20 ms overlap, ERB gammatone bank).
// Writes `num_frames x (num_coeffs + 1)` column-major `[logE, c1..cN]` into `coeffs`,
// and optionally 9-point Furui `delta` and `delta_delta` (same shape).
[[nodiscard]] Error gtcc(ArrayRef<f64> x, f64 sample_rate, usize num_coeffs, MutMatRef<f64> coeffs,
                         MutMatRef<f64> delta = {}, MutMatRef<f64> delta_delta = {},
                         Allocator* alloc = nullptr);
[[nodiscard]] Error gtcc(ArrayRef<f32> x, f32 sample_rate, usize num_coeffs, MutMatRef<f32> coeffs,
                         MutMatRef<f32> delta = {}, MutMatRef<f32> delta_delta = {},
                         Allocator* alloc = nullptr);

enum class LogEnergyMode : u8 {
    Append = 0,
    Replace,
    Ignore,
};

enum class GtccFilterDomain : u8 {
    Frequency = 0,
    Time,
};

struct CepstralPipeOptions {
    ArrayRef<f64> window = {};
    usize overlap = Limits<usize>::kMax;
    usize fft_len = 0;
    usize num_coeffs = 13;
    LogEnergyMode log_energy = LogEnergyMode::Append;
    CepstralRectification rectification = CepstralRectification::Log;
    usize delta_window_length = 9;
    f64 freq_lo = 50.0;
    f64 freq_hi = -1.0;
    GtccFilterDomain filter_domain = GtccFilterDomain::Frequency;
};

[[nodiscard]] Error mfcc_batch(MatRef<f64> x, f64 sample_rate, const CepstralPipeOptions& opts,
                               keel::MutVolRef<f64> coeffs_out,
                               keel::MutVolRef<f64> delta_out = {},
                               keel::MutVolRef<f64> delta_delta_out = {},
                               MutArrayRef<f64> loc_out = {}, Allocator* alloc = nullptr);
[[nodiscard]] Error gtcc_batch(MatRef<f64> x, f64 sample_rate, const CepstralPipeOptions& opts,
                               keel::MutVolRef<f64> coeffs_out,
                               keel::MutVolRef<f64> delta_out = {},
                               keel::MutVolRef<f64> delta_delta_out = {},
                               MutArrayRef<f64> loc_out = {}, Allocator* alloc = nullptr);

// ============================================================================
// Pitch & Harmonic Ratio Estimation (f64 & f32)
// ============================================================================

enum class PitchMethod : u8 {
    Ncf = 0, // Normalized Cross-Correlation Function
    Cep,     // Real Cepstrum (Noll 1967)
    Pef,     // Pitch Estimation Filter (Gonzalez & Brookes 2011)
    Lhs,     // Log Harmonic Summation (Hermes 1988)
    Srh,     // Summation of Residual Harmonics (Drugman & Alwan 2011)
};

struct PitchOptions {
    f64 min_freq = 50.0;
    f64 max_freq = 400.0;
    PitchMethod method = PitchMethod::Ncf;
    usize window_length = 0;
    usize overlap_length = Limits<usize>::kMax;
    usize median_filter_length = 1;
};

// Fundamental frequency f0 estimation (52 ms window, 42 ms overlap).
// Requires `f0_out.size() >= audio_frame_count(x.size(), sample_rate, 0.052, 0.042)`.
[[nodiscard]] Error pitch(ArrayRef<f64> x, f64 sample_rate, MutArrayRef<f64> f0_out,
                          Allocator* alloc = nullptr);
[[nodiscard]] Error pitch(ArrayRef<f64> x, f64 sample_rate, const PitchOptions& opts,
                          MutArrayRef<f64> f0_out, Allocator* alloc = nullptr);
[[nodiscard]] Error pitch_batch(MatRef<f64> x, f64 sample_rate, const PitchOptions& opts,
                                MutMatRef<f64> f0_out, MutArrayRef<f64> loc_out = {},
                                Allocator* alloc = nullptr);
[[nodiscard]] Error pitch(ArrayRef<f32> x, f32 sample_rate, MutArrayRef<f32> f0_out,
                          Allocator* alloc = nullptr);
[[nodiscard]] Error pitch(ArrayRef<f32> x, f32 sample_rate, const PitchOptions& opts,
                          MutArrayRef<f32> f0_out, Allocator* alloc = nullptr);

// MPEG-7 / Peeters harmonic ratio per frame (30 ms periodic Hamming window, 20 ms overlap).
// Requires `hr_out.size() >= audio_frame_count(x.size(), sample_rate, 0.03, 0.02)`.
[[nodiscard]] Error harmonic_ratio(ArrayRef<f64> x, f64 sample_rate, MutArrayRef<f64> hr_out,
                                   Allocator* alloc = nullptr);
[[nodiscard]] Error harmonic_ratio_batch(MatRef<f64> x, f64 sample_rate, ArrayRef<f64> window,
                                         usize overlap, MutMatRef<f64> hr_out,
                                         Allocator* alloc = nullptr);
[[nodiscard]] Error harmonic_ratio(ArrayRef<f32> x, f32 sample_rate, MutArrayRef<f32> hr_out,
                                   Allocator* alloc = nullptr);

// ============================================================================
// Surround Speaker Roles, Arrangements & Stereo / Mid-Side Mixdown
// ============================================================================

enum class SpeakerRole : u8 {
    None = 0,
    Mono,
    Left,
    Right,
    Center,
    Lfe,
    SurroundLeft,
    SurroundRight,
    RearLeft,
    RearRight,
    FrontLeftCenter,
    FrontRightCenter,
    RearCenter,
    SideLeft,
    SideRight,
    TopCenter,
    TopFrontLeft,
    TopFrontCenter,
    TopFrontRight,
    TopRearLeft,
    TopRearCenter,
    TopRearRight,
};

enum class ChannelArrangement : u8 {
    Custom = 0,
    Mono,        // M (1)
    Stereo,      // L, R (2)
    Stereo21,    // L, R, LFE (3)
    Lcr,         // L, R, C (3)
    Quad,        // L, R, Ls, Rs (4)
    Surround41,  // L, R, LFE, Ls, Rs (5)
    Surround50,  // L, R, C, Ls, Rs (5)
    Surround51,  // L, R, C, LFE, Ls, Rs (6, ITU-R BS.775 / SMPTE)
    Surround71,  // L, R, C, LFE, Ls, Rs, Lrs, Rrs (8)
    Atmos514,    // L, R, C, LFE, Ls, Rs, Tfl, Tfr, Trl, Trr (10)
    Atmos714,    // L, R, C, LFE, Ls, Rs, Lrs, Rrs, Tfl, Tfr, Trl, Trr (12)
};

[[nodiscard]] usize arrangement_channel_count(ChannelArrangement arr) noexcept;
[[nodiscard]] Error arrangement_roles(ChannelArrangement arr, MutArrayRef<SpeakerRole> roles_out) noexcept;

// ITU-R BS.1770-5 channel loudness power weight (`1.0` front/center, `1.41` surround/rear, `0.0` LFE/None).
[[nodiscard]] f64 speaker_bs1770_weight(SpeakerRole role) noexcept;

// Mid-Side <-> Left-Right conversions (`mid = 0.5*(L+R), side = 0.5*(L-R)`, `L = mid+side, R = mid-side`; safe in-place).
[[nodiscard]] Error lr_to_ms(ArrayRef<f64> left, ArrayRef<f64> right, MutArrayRef<f64> mid_out,
                             MutArrayRef<f64> side_out) noexcept;
[[nodiscard]] Error ms_to_lr(ArrayRef<f64> mid, ArrayRef<f64> side, MutArrayRef<f64> left_out,
                             MutArrayRef<f64> right_out) noexcept;
[[nodiscard]] Error lr_to_ms(ArrayRef<f32> left, ArrayRef<f32> right, MutArrayRef<f32> mid_out,
                             MutArrayRef<f32> side_out) noexcept;
[[nodiscard]] Error ms_to_lr(ArrayRef<f32> mid, ArrayRef<f32> side, MutArrayRef<f32> left_out,
                             MutArrayRef<f32> right_out) noexcept;

// ITU-R BS.775-3 multichannel mixdown to stereo (`C` at -3 dB, surround/rear at -3 dB, `LFE` excluded).
[[nodiscard]] Error mixdown_to_stereo(ArrayRef<ArrayRef<f64>> planes_in, ArrayRef<SpeakerRole> roles,
                                      MutArrayRef<f64> left_out, MutArrayRef<f64> right_out) noexcept;
[[nodiscard]] Error mixdown_to_stereo(ArrayRef<ArrayRef<f32>> planes_in, ArrayRef<SpeakerRole> roles,
                                      MutArrayRef<f32> left_out, MutArrayRef<f32> right_out) noexcept;
[[nodiscard]] Error mixdown_interleaved_to_stereo(ArrayRef<f64> interleaved_in,
                                                  ChannelArrangement arrangement,
                                                  MutArrayRef<f64> stereo_interleaved_out) noexcept;
[[nodiscard]] Error mixdown_interleaved_to_stereo(ArrayRef<f32> interleaved_in,
                                                  ChannelArrangement arrangement,
                                                  MutArrayRef<f32> stereo_interleaved_out) noexcept;

// ============================================================================
// IEC 61672-1 & ITU-R BS.1770 Acoustic Weighting Curves (A, B, C, Z, K)
// ============================================================================

enum class WeightingCurve : u8 {
    A = 0, // IEC 61672-1 A-weighting (0 dB @ 1 kHz)
    B,     // IEC 60651 / ANSI S1.4 B-weighting (0 dB @ 1 kHz)
    C,     // IEC 61672-1 C-weighting (0 dB @ 1 kHz)
    Z,     //IEC 61672-1 Z-weighting (flat unity gain, 0 dB)
    K,     // ITU-R BS.1770-5 K-weighting (head-shelf + RLB high-pass)
};

struct AudioBiquad {
    f64 b0 = 1.0;
    f64 b1 = 0.0;
    f64 b2 = 0.0;
    f64 a1 = 0.0;
    f64 a2 = 0.0;
};

struct WeightingCascade {
    StaticArray<AudioBiquad, 3> sections{};
    usize num_sections = 0;
};

// Analytical frequency-domain magnitude weighting (linear gain & dB; A/B/C/Z normalized to 1.0 / 0 dB at 1 kHz).
[[nodiscard]] Result<f64> weighting_gain_linear(WeightingCurve curve, f64 freq_hz) noexcept;
[[nodiscard]] Result<f64> weighting_gain_db(WeightingCurve curve, f64 freq_hz,
                                            f64 floor_db = kDefaultFloorDb) noexcept;

[[nodiscard]] Error weighting_gain_linear(WeightingCurve curve, ArrayRef<f64> freqs_hz,
                                          MutArrayRef<f64> gain_out) noexcept;
[[nodiscard]] Error weighting_gain_linear(WeightingCurve curve, ArrayRef<f32> freqs_hz,
                                          MutArrayRef<f32> gain_out) noexcept;
[[nodiscard]] Error weighting_gain_db(WeightingCurve curve, ArrayRef<f64> freqs_hz,
                                      MutArrayRef<f64> gain_db_out,
                                      f64 floor_db = kDefaultFloorDb) noexcept;
[[nodiscard]] Error weighting_gain_db(WeightingCurve curve, ArrayRef<f32> freqs_hz,
                                      MutArrayRef<f32> gain_db_out,
                                      f32 floor_db = kDefaultFloorDbF32) noexcept;

// Time-domain digital IIR weighting cascade design & stateful/stateless filtering.
[[nodiscard]] Result<WeightingCascade> design_weighting_cascade(WeightingCurve curve,
                                                                f64 sample_rate) noexcept;

class WeightingFilter {
public:
    WeightingFilter() noexcept = default;
    explicit WeightingFilter(const WeightingCascade& cascade) noexcept : m_cascade(cascade) {}

    [[nodiscard]] static Result<WeightingFilter> create(WeightingCurve curve, f64 sample_rate) noexcept;

    void reset() noexcept {
        for (usize i = 0; i < 3; ++i) {
            m_s1[i] = 0.0;
            m_s2[i] = 0.0;
        }
    }

    [[nodiscard]] Error process(ArrayRef<f64> in, MutArrayRef<f64> out) noexcept;
    [[nodiscard]] Error process(ArrayRef<f32> in, MutArrayRef<f32> out) noexcept;

    [[nodiscard]] const WeightingCascade& cascade() const noexcept { return m_cascade; }

private:
    WeightingCascade m_cascade{};
    f64 m_s1[3]{0.0, 0.0, 0.0};
    f64 m_s2[3]{0.0, 0.0, 0.0};
};

[[nodiscard]] Error apply_weighting(WeightingCurve curve, f64 sample_rate, ArrayRef<f64> in,
                                    MutArrayRef<f64> out) noexcept;
[[nodiscard]] Error apply_weighting(WeightingCurve curve, f64 sample_rate, ArrayRef<f32> in,
                                    MutArrayRef<f32> out) noexcept;

// ============================================================================
// ITU-R BS.1770-5 / EBU R128 Loudness, LRA & True-Peak Meter
// ============================================================================

struct LoudnessResult {
    f64 integrated_lufs = -Limits<f64>::infinity();     // Two-stage gated (-70 LUFS abs, -10 LU rel)
    f64 loudness_range_lu = 0.0;                        // EBU Tech 3342 LRA (10th..95th percentile)
    f64 momentary_lufs = -Limits<f64>::infinity();      // Latest 400 ms window (100 ms hop)
    f64 short_term_lufs = -Limits<f64>::infinity();     // Latest 3.0 s window (100 ms hop)
    f64 max_momentary_lufs = -Limits<f64>::infinity();  // Peak 400 ms Momentary LUFS
    f64 max_short_term_lufs = -Limits<f64>::infinity(); // Peak 3.0 s Short-Term LUFS
    f64 sample_peak_linear = 0.0;                       // Max |x| across channels
    f64 sample_peak_dbfs = -Limits<f64>::infinity();    // 20 * log10(sample_peak_linear)
    f64 true_peak_linear = 0.0;                         // Max 4x-oversampled |x_tp| (ITU-R BS.1770-5 Annex 2)
    f64 true_peak_dbtp = -Limits<f64>::infinity();      // 20 * log10(true_peak_linear)
};

// Move-only, zero-allocation-in-process streaming EBU R128 / ITU-R BS.1770-5 meter.
class EbuR128Meter {
public:
    static constexpr u32 kMaxChannels = 64;

    EbuR128Meter() noexcept = default;
    ~EbuR128Meter() noexcept;

    EbuR128Meter(const EbuR128Meter&) = delete;
    EbuR128Meter& operator=(const EbuR128Meter&) = delete;
    EbuR128Meter(EbuR128Meter&& other) noexcept;
    EbuR128Meter& operator=(EbuR128Meter&& other) noexcept;

    [[nodiscard]] static Result<EbuR128Meter> create(f64 sample_rate, u32 channels,
                                                     ChannelArrangement arrangement = ChannelArrangement::Custom,
                                                     bool compute_true_peak = true,
                                                     Allocator* alloc = nullptr);

    [[nodiscard]] static Result<EbuR128Meter> create_with_roles(f64 sample_rate,
                                                                ArrayRef<SpeakerRole> roles,
                                                                bool compute_true_peak = true,
                                                                Allocator* alloc = nullptr);

    [[nodiscard]] bool is_valid() const noexcept { return m_state != nullptr; }
    [[nodiscard]] u32 channels() const noexcept;
    [[nodiscard]] f64 sample_rate() const noexcept;

    // Resets all filter states, windows, histograms, and peak trackers without freeing memory.
    void reset() noexcept;

    // Zero-allocation real-time streaming ingestion (accepts arbitrary frame counts, including 1 frame).
    [[nodiscard]] Error process_interleaved(ArrayRef<f64> interleaved_samples) noexcept;
    [[nodiscard]] Error process_interleaved(ArrayRef<f32> interleaved_samples) noexcept;
    [[nodiscard]] Error process_planar(ArrayRef<ArrayRef<f64>> channel_planes) noexcept;
    [[nodiscard]] Error process_planar(ArrayRef<ArrayRef<f32>> channel_planes) noexcept;

    // Computes all EBU R128 / BS.1770-5 loudness & peak metrics in O(1) bounded time with zero allocations.
    [[nodiscard]] LoudnessResult snapshot() const noexcept;

    [[nodiscard]] f64 channel_sample_peak_linear(u32 channel) const noexcept;
    [[nodiscard]] f64 channel_true_peak_linear(u32 channel) const noexcept;
    [[nodiscard]] f64 channel_true_peak_dbtp(u32 channel) const noexcept;

private:
    struct State;
    EbuR128Meter(State* st, Allocator* alloc) noexcept : m_state(st), m_alloc(alloc) {}

    State* m_state = nullptr;
    Allocator* m_alloc = nullptr;
};

[[nodiscard]] Result<LoudnessResult> measure_loudness_mono(ArrayRef<f64> samples, f64 sample_rate,
                                                           bool compute_true_peak = true,
                                                           Allocator* alloc = nullptr);
[[nodiscard]] Result<LoudnessResult> measure_loudness_mono(ArrayRef<f32> samples, f64 sample_rate,
                                                           bool compute_true_peak = true,
                                                           Allocator* alloc = nullptr);

[[nodiscard]] Result<LoudnessResult> measure_loudness_interleaved(
    ArrayRef<f64> interleaved_samples, u32 channels, f64 sample_rate,
    ChannelArrangement arrangement = ChannelArrangement::Custom, bool compute_true_peak = true,
    Allocator* alloc = nullptr);
[[nodiscard]] Result<LoudnessResult> measure_loudness_interleaved(
    ArrayRef<f32> interleaved_samples, u32 channels, f64 sample_rate,
    ChannelArrangement arrangement = ChannelArrangement::Custom, bool compute_true_peak = true,
    Allocator* alloc = nullptr);

[[nodiscard]] Result<LoudnessResult> measure_loudness_planar(
    ArrayRef<ArrayRef<f64>> channel_planes, f64 sample_rate,
    ChannelArrangement arrangement = ChannelArrangement::Custom, bool compute_true_peak = true,
    Allocator* alloc = nullptr);
[[nodiscard]] Result<LoudnessResult> measure_loudness_planar(
    ArrayRef<ArrayRef<f32>> channel_planes, f64 sample_rate,
    ChannelArrangement arrangement = ChannelArrangement::Custom, bool compute_true_peak = true,
    Allocator* alloc = nullptr);

} // namespace stem::audio
