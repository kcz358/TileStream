class Capture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.previous = 0;
    this.inputIndex = 0;
    this.outputIndex = 0;
    this.samples = new Int16Array(16000);
    this.filled = 0;
    this.enabled = false;
    this.port.onmessage = () => {
      this.enabled = true;
      this.previous = 0;
      this.inputIndex = 0;
      this.outputIndex = 0;
      this.filled = 0;
    };
  }
  process(inputs) {
    const channels = inputs[0];
    if (!this.enabled || !channels.length) return true;
    for (let i = 0; i < channels[0].length; i++, this.inputIndex++) {
      let current = 0;
      for (const channel of channels) current += channel[i] / channels.length;
      while (this.outputIndex * sampleRate / 16000 <= this.inputIndex) {
        const position = this.outputIndex * sampleRate / 16000;
        const fraction = position - (this.inputIndex - 1);
        const value = this.inputIndex === 0 ? current : this.previous + (current - this.previous) * fraction;
        this.samples[this.filled++] = Math.round(Math.max(-1, Math.min(1, value)) * 32767);
        this.outputIndex++;
        if (this.filled === 16000) {
          this.port.postMessage(this.samples.buffer, [this.samples.buffer]);
          this.samples = new Int16Array(16000);
          this.filled = 0;
        }
      }
      this.previous = current;
    }
    return true;
  }
}
registerProcessor('tilestream-capture', Capture);
