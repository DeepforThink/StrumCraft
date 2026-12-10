/**
 * Browser-side PCM WAV Recorder supporting both:
 *  - Browser Tab Audio Capture (getDisplayMedia for NetEase / QQ Music / Bilibili web)
 *  - Microphone Capture (getUserMedia)
 * Produces standard 16-bit PCM WAV Blobs directly with real-time RMS level metering.
 */

function encodeWavBlob(chunks, sampleRate) {
  let totalLen = 0;
  for (const c of chunks) totalLen += c.length;
  const pcm = new Int16Array(totalLen);
  let offset = 0;
  for (const c of chunks) {
    for (let i = 0; i < c.length; i++) {
      const s = Math.max(-1, Math.min(1, c[i]));
      pcm[offset++] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
  }

  const buffer = new ArrayBuffer(44 + pcm.byteLength);
  const view = new DataView(buffer);
  const writeStr = (pos, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(pos + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + pcm.byteLength, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM header size
  view.setUint16(20, 1, true);  // PCM format
  view.setUint16(22, 1, true);  // mono (downmixed cleanly for MIR)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, pcm.byteLength, true);

  new Int16Array(buffer, 44).set(pcm);
  return new Blob([buffer], { type: "audio/wav" });
}

export class BrowserWavRecorder {
  constructor(onProgress) {
    this.onProgress = onProgress;
    this.stream = null;
    this.ctx = null;
    this.processor = null;
    this.source = null;
    this.chunks = [];
    this.sampleRate = 44100;
    this.recording = false;
    this.startTime = 0;
  }

  async startTabCapture() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getDisplayMedia) {
      throw new Error("当前浏览器不支持标签页音频捕获，建议使用 Chrome / Edge 或切换到「桌面音乐 App 直采」。");
    }
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: true,
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    const audioTracks = stream.getAudioTracks();
    if (!audioTracks || audioTracks.length === 0) {
      stream.getTracks().forEach((t) => t.stop());
      throw new Error("未检测到标签页音频轨！请在弹窗中选择包含音乐的标签页，并勾选「同时共享标签页音频」。");
    }
    // Keep only audio tracks; stop video preview immediately to save CPU
    stream.getVideoTracks().forEach((t) => t.stop());
    this._startFromStream(new MediaStream(audioTracks));
  }

  async startMicCapture() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("当前浏览器不支持麦克风录制。");
    }
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    this._startFromStream(stream);
  }

  _startFromStream(stream) {
    this.cancel();
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AudioCtx();
    this.sampleRate = this.ctx.sampleRate;
    this.stream = stream;
    this.chunks = [];
    this.recording = true;
    this.startTime = performance.now();

    this.source = this.ctx.createMediaStreamSource(stream);
    this.processor = this.ctx.createScriptProcessor(4096, 2, 1);

    this.processor.onaudioprocess = (e) => {
      if (!this.recording) return;
      const inL = e.inputBuffer.getChannelData(0);
      const inR = e.inputBuffer.numberOfChannels > 1 ? e.inputBuffer.getChannelData(1) : inL;
      const mono = new Float32Array(inL.length);
      let sumSq = 0;
      for (let i = 0; i < inL.length; i++) {
        const v = 0.5 * (inL[i] + inR[i]);
        mono[i] = v;
        sumSq += v * v;
      }
      this.chunks.push(mono);
      const rms = Math.min(1, Math.sqrt(sumSq / mono.length) * 3.0);
      const elapsed = (performance.now() - this.startTime) / 1000;
      if (this.onProgress) {
        this.onProgress({ seconds: elapsed, level: rms });
      }
    };

    // Connect through a zero-gain sink so we record without echo feedback
    const silentGain = this.ctx.createGain();
    silentGain.gain.value = 0;
    this.source.connect(this.processor);
    this.processor.connect(silentGain);
    silentGain.connect(this.ctx.destination);
  }

  stop() {
    if (!this.recording) return null;
    this.recording = false;
    const blob = encodeWavBlob(this.chunks, this.sampleRate);
    this._cleanup();
    return blob;
  }

  cancel() {
    this.recording = false;
    this._cleanup();
  }

  _cleanup() {
    if (this.processor) {
      try { this.processor.disconnect(); } catch (_) {}
      this.processor = null;
    }
    if (this.source) {
      try { this.source.disconnect(); } catch (_) {}
      this.source = null;
    }
    if (this.stream) {
      this.stream.getTracks().forEach((t) => t.stop());
      this.stream = null;
    }
    if (this.ctx) {
      try { this.ctx.close(); } catch (_) {}
      this.ctx = null;
    }
    this.chunks = [];
  }
}
