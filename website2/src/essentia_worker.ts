
let essentia: any = null;

// browsers only guarantee that we will receive messages sent before the worker first returns
// (thus, top level await is a bad idea in general)
// so we store messages in a queue until the imports are done resolving.
let queue: unknown[] = [];

function post(message: OutputMessage) {
  postMessage(message);
}

// @ts-ignore
import('essentia.js/dist/essentia.js-core.es.js').then(({default: Essentia}) => {
// @ts-ignore
  import('essentia.js/dist/essentia-wasm.es.js').then(({EssentiaWASM}) => {
    essentia = new Essentia(EssentiaWASM);

    console.log('Essentia loaded!');
    for (const message of queue) {
      run(message);
    }

    queue.length = 0;
  })
});


addEventListener('message', e => {
  if (essentia) {
    run(e.data);
  } else {
    queue.push(e.data);
  }
});

export interface InputMessage {
  left: Float32Array,
  right: Float32Array
}

export type OutputMessage =
{ type: 'OK', features: Float32Array[][] } |
{ type: 'STATUS', channel: number, current: number, total: number };

const settings = {
    sampleRate: 44100.0,
    windowSizes: [1024, 2048, 4096],
    melBands: 80,
    melLowestFrequency: 27.5,
    melHighestFrequency: 16000.0,
    frameHop: 441,
    logScale: true,
};

async function run(data: unknown) {
  // todo: use integrity verification lib
  const message = data as InputMessage;

  console.log('ESSENTIA worker running...');

  const vector = (array: Float32Array) => essentia.arrayToVector(array);
  const array = (vector: unknown) => essentia.vectorToArray(vector);

  const mixed = essentia.MonoMixer(vector(message.left), vector(message.right)).audio;

  const featureChannels: Float32Array[][] = [];

  for (let channel = 0; channel < settings.windowSizes.length; channel++) {
    const features = [];
    
    const windowSize = settings.windowSizes[channel];

    const frames = essentia.FrameGenerator(array(mixed), windowSize, settings.frameHop);

    for (let i = 0; i < frames.size(); i++) {
      const frame = frames.get(i);
    
      let window = essentia.Windowing(
        frame,
        undefined, // normalized
        windowSize, // size
        'blackmanharris62' // type
      ).frame;

      const spectrum = essentia.Spectrum(window, windowSize).spectrum;

      const mel = essentia.MelBands(
        spectrum,
        settings.melHighestFrequency, // highFrequencyBound,
        (windowSize / 2) + 1, // inputSize
        false, // log
        settings.melLowestFrequency, // lowFrequencyBound
        undefined, // normalize
        settings.melBands // numberBands
      ).bands;

      features.push(array(mel));

      if (i % 100 == 0) {
        post({type: 'STATUS', channel, current: i, total: frames.size()});
      }
    }

    featureChannels.push(features);
  }

  if (settings.logScale) {
    // TODO: rename indices for clarity
    for (let c = 0; c < featureChannels.length; c++) {
      for (let i = 0; i < featureChannels[c].length; i++) {
        for (let j = 0; j < featureChannels[c][i].length; j++) {
          featureChannels[c][i][j] = Math.log(featureChannels[c][i][j] + 1e-16)
        }
      }
    }
  }

  post({ type: 'OK', features: featureChannels });
}
