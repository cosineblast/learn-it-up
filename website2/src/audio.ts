
import {FFmpeg} from '@ffmpeg/ffmpeg';
import {toBlobURL} from '@ffmpeg/util';
import EssentiaWorker from './essentia_worker?worker';
import type { OutputMessage } from './essentia_worker';

import {numpy as np} from '@jax-js/jax';

export class FFmpegWrapper {

  constructor(
    private ffmpeg = new FFmpeg()
  ){ }

  async load() {
    if (this.ffmpeg.loaded) {
      return;
    }

    this.ffmpeg.on('log', ({message: msg}) => {
      console.log(msg);
    });

    const baseURL = 'https://cdn.jsdelivr.net/npm/@ffmpeg/core-mt@0.12.10/dist/esm';

    await this.ffmpeg.load({
      coreURL: await toBlobURL(`${baseURL}/ffmpeg-core.js`, 'text/javascript'),
      wasmURL: await toBlobURL(`${baseURL}/ffmpeg-core.wasm`, 'application/wasm'),
      workerURL: await toBlobURL(`${baseURL}/ffmpeg-core.worker.js`, 'text/javascript'),
    });
  }
  
  async convertAudioInput(bytes: Uint8Array): Promise<Uint8Array<ArrayBuffer>> {
    await this.ffmpeg.writeFile('raw_input', bytes);

    await this.ffmpeg.exec(['-i', 'raw_input', '-b', '128k', '-ar', '44100', 'output.mp3'])

    const data = await this.ffmpeg.readFile('output.mp3');   

    if (typeof data == 'string') {
      console.error('ffmpeg.wasm did not return Uint8Array', data);
      throw new Error('ffmpeg.wasm did not return Uint8array')
    }

    return new Uint8Array(data);
  }
}




export class AudioFeatureLoader {

  private eventHandler: (data: OutputMessage) => void = () => {};
  
  constructor(
    private audioContext = new OfflineAudioContext({
      numberOfChannels: 2,
      length: 44100 * 180,
      sampleRate: 44100
    }),

    private worker = new EssentiaWorker()
  ) {
    worker.onmessage = event => this.eventHandler(event.data);
  }

  // TODO: rxjs
  async run(bytes: Uint8Array<ArrayBuffer>, onUpdate?: (status: UpdateStatus) => void): Promise<Float32Array[][]> {
    const audioBuffer = await this.audioContext.decodeAudioData(bytes.buffer);

    console.log('SampleRate', audioBuffer.sampleRate)
    console.log('Duration', audioBuffer.duration)
    console.log('Length', audioBuffer.length)
    console.log('Channel Count', audioBuffer.numberOfChannels)
    console.log('Sample count:', audioBuffer.length);

    // TODO: limit duration to 180s
    console.assert(audioBuffer.numberOfChannels == 2);
    console.assert(audioBuffer.duration <= 180);
    console.assert(audioBuffer.sampleRate == 44100);

    const leftSum = np.array(audioBuffer.getChannelData(0)).sum().item();
    const rightSum = np.array(audioBuffer.getChannelData(1)).sum().item();
    
    console.log('Mono audio sum:', (leftSum + rightSum) / 2);

    this.worker.postMessage({ left: audioBuffer.getChannelData(0), right: audioBuffer.getChannelData(1) });

    return await new Promise((resolve, reject) => {
       this.eventHandler = data => {
        if (data.type == 'OK') {
          resolve(data.features);
        } else if (data.type == 'STATUS') {
          if (onUpdate) {
            onUpdate({channel: data.channel, current: data.current, total: data.total});
          }
        } else {
          console.error('Worked did not return OK, got', data);
          reject(new Error('Worker did not return OK'));
        }
      };
    });
  }
}

export type UpdateStatus = { channel: number, current: number, total: number };
