form ExtractAcoustic
    sentence audio_file
endform

sound = Read from file: audio_file$
pitch = To Pitch: 0.0, 75.0, 600.0
pitch_mean = Get mean: 0.0, 0.0, "Hertz"
pitch_std = Get standard deviation: 0.0, 0.0, "Hertz"
pitch_min = Get minimum: 0.0, 0.0, "Hertz", "Parabolic"
pitch_max = Get maximum: 0.0, 0.0, "Hertz", "Parabolic"

selectObject: sound
point_process = To PointProcess (periodic, cc): 75.0, 600.0
jitter_local = Get jitter (local): 0.0, 0.0, 0.0001, 0.02, 1.3
jitter_rap = Get jitter (rap): 0.0, 0.0, 0.0001, 0.02, 1.3
jitter_ppq5 = Get jitter (ppq5): 0.0, 0.0, 0.0001, 0.02, 1.3

selectObject: sound
plusObject: point_process
shimmer_local = Get shimmer (local): 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6
shimmer_apq3 = Get shimmer (apq3): 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6
shimmer_apq5 = Get shimmer (apq5): 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6

selectObject: sound
harmonicity = To Harmonicity (cc): 0.01, 75.0, 0.1, 4.5
hnr_mean = Get mean: 0.0, 0.0

writeInfoLine: pitch_mean, ",", pitch_std, ",", pitch_min, ",", pitch_max, ",", jitter_local, ",", jitter_rap, ",", jitter_ppq5, ",", shimmer_local, ",", shimmer_apq3, ",", shimmer_apq5, ",", hnr_mean
