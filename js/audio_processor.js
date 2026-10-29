/**
 * Audio Processor Service
 * Handles microphone recording, decoding, and standard 16-bit PCM WAV encoding.
 */
class AudioProcessor {
  static writeWavHeader(view, dataLength, sampleRate) {
    const writeString = (offset, string) => {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    };
    writeString(0, 'RIFF');
    view.setUint32(4, 36 + dataLength, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);          // Subchunk1Size (16 for PCM)
    view.setUint16(20, 1, true);           // AudioFormat (1 for PCM)
    view.setUint16(22, 1, true);           // NumChannels (1 = Mono)
    view.setUint32(24, sampleRate, true);  // SampleRate
    view.setUint32(28, sampleRate * 2, true); // ByteRate (SampleRate * 1 * 2)
    view.setUint16(32, 2, true);           // BlockAlign (1 * 2)
    view.setUint16(34, 16, true);          // BitsPerSample (16-bit)
    writeString(36, 'data');
    view.setUint32(40, dataLength, true);
  }

  static convertBufferToWavBlob(audioBuffer) {
    let channelData = audioBuffer.getChannelData(0);
    if (audioBuffer.numberOfChannels > 1) {
      const left = audioBuffer.getChannelData(0);
      const right = audioBuffer.getChannelData(1);
      channelData = new Float32Array(audioBuffer.length);
      for (let i = 0; i < audioBuffer.length; i++) {
        channelData[i] = 0.5 * (left[i] + right[i]);
      }
    }

    const dataLength = channelData.length * 2;
    const arrayBuffer = new ArrayBuffer(44 + dataLength);
    const view = new DataView(arrayBuffer);

    this.writeWavHeader(view, dataLength, audioBuffer.sampleRate);

    let offset = 44;
    for (let i = 0; i < channelData.length; i++) {
      const sample = Math.max(-1, Math.min(1, channelData[i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7FFF, true);
      offset += 2;
    }

    return new Blob([view], { type: 'audio/wav' });
  }

  static async decodeBlobToWav(rawBlob, targetSampleRate = 16000) {
    const audioContext = new (window.AudioContext || window.webkitAudioContext)({
      sampleRate: targetSampleRate,
    });
    const arrayBuffer = await rawBlob.arrayBuffer();
    const decodedAudio = await audioContext.decodeAudioData(arrayBuffer);
    const wavBlob = this.convertBufferToWavBlob(decodedAudio);
    await audioContext.close();
    return wavBlob;
  }
}

window.AudioProcessor = AudioProcessor;
