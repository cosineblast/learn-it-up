
import ort from 'onnxruntime-web';
import * as model from './model';
import { DType, numpy as np } from '@jax-js/jax';
import type { UpdateStatus } from './audio';

const VALID_DIFFICULTIES = ['2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23'];

export interface RawInput {
  files: FileList | null,
  seed: string,
  difficulty: string,
}

export interface Input {
  file: File,
  seed: number,
  difficulty: string
}

export type Result<A, B> = { status: 'ok', value: A } | { status: 'error', message: B };
export function ok<A>(x: A): { status: 'ok', value: A } { return { status: 'ok', value: x } };
export function err<B>(x: B): { status: 'error', message: B } { return { status: 'error', message: x } };

export function validate({ files, seed, difficulty }: RawInput): Result<Input, string> {
  if (!VALID_DIFFICULTIES.includes(difficulty)) {
    return err('INVALID DIFFICULTY');
  }

  if (!/\d{1,4}/.test(seed)) {
    return err('INVALID SEED');
  }

  if (files == null || files.length == 0) {
    return err('MISSING FILE');
  }

  if (files.length != 1) {
    return err('TOO MANY FILES');
  }

  return ok({
    file: files[0],
    seed: Number.parseInt(seed),
    difficulty: difficulty
  });
}

export type SubmitResult = {
  type: 'error',
  errorStatus: string,
} | {
  type: 'ok',
  stepfile: string,
  filename: string,
  newAudio: Uint8Array<ArrayBuffer>,
  newAudioFilename: string
}

interface SubmitIO {
  setStatus: (status: string) => void
  prepareFFmpeg: () => Promise<void>,
  runFFmpeg: (input: Uint8Array<ArrayBuffer>) => Promise<Uint8Array<ArrayBuffer>>
  loadFeatures: (bytes: Uint8Array<ArrayBuffer>, onUpdate: (status: UpdateStatus) => void) => Promise<Float32Array[][]>
  fetchOnsetModel: () => Promise<model.OnsetModelFn>,
  fetchSelectionModel: () => Promise<model.SelectionModelFn>,
  fetchThresholds: () => Promise<Map<string, number>>,
}

export async function submit(io: SubmitIO, rawInput: RawInput): Promise<SubmitResult> {
  let result = validate(rawInput);

  if (result.status == 'error') {
    return { type: 'error', errorStatus: result.message };
  }

  io.setStatus('Fetching model...')

  const program = await io.fetchOnsetModel();
  const thresholds = await io.fetchThresholds();
  const selectionProgram = await io.fetchSelectionModel();

  const input = result.value;
  const file = input.file;

  io.setStatus('Reading input file...');
  const fileBytes = await file.bytes();

  io.setStatus('Loading ffmpeg...');
  await io.prepareFFmpeg();
  io.setStatus('ffmpeg loaded!');

  io.setStatus('Running ffmpeg...');
  const processedSong = await io.runFFmpeg(fileBytes);

  io.setStatus('Loading features...');

  // we need to copy this because loadFeatures empties the array.
  // TODO: learn how to use OfflineAudioContext without yeeting source array
  const features = await io.loadFeatures(new Uint8Array(processedSong), info => {
    io.setStatus(`[${info.channel + 1}/3] (${info.current + 1}/${info.total})`);
  });

  const tensor = model.featuresToTensor(features);

  console.log('Feature shape:', tensor.ref.shape);
  console.log('Feature sum:', np.sum(tensor.ref).item());
  console.log('Feature[0] sum:', np.sum(tensor.ref.slice(0)).item());

  io.setStatus('Running onset model...');

  console.log('Input shape', tensor.ref.shape);
  console.log('Difficulty:', input.difficulty);

  const placements = await model.runOnsetModel(tensor,
    program,
    Number.parseInt(input.difficulty),
    thresholds.get(input.difficulty) ?? 0.225)

  io.setStatus(`LETS GOUUUUU!!! Generated ${placements.length} steps`);

  console.log({placements});

  const sequence = await model.runSelectionModel(placements, selectionProgram);

  io.setStatus(`NICE! Generated step sequence`);

  console.log({sequence});

  const base = fileBasename(input.file.name);

  const newAudioName = `${base}.mp3`;
  const stepfileName = `${base}.ssc`;

  const stepfile = buildStepfile(placements, sequence, newAudioName, `S${input.difficulty}`);

  return {
    type: 'ok',
    stepfile,
    filename: stepfileName,
    newAudio: processedSong,
    newAudioFilename: newAudioName
  };
}

function fileBasename(name: string): string {
  const parts = name.split('.');
  parts.pop();
  return parts.join('.');
}

export function ortOnsetModelFn(program: ort.InferenceSession): model.OnsetModelFn {
  return async (x, difficulty) => {

    const output = await program.run({
      x: await npToOrtTensor(x),
      difficulty: await npToOrtTensor(difficulty)
     });

    return ortToNp(output.log_scores);
  };
}

export function ortSelectionModelFn(program: ort.InferenceSession): model.SelectionModelFn {
  return async (x, extra, [state0, state1]) => {
    const output = await program.run({
      x: await npToOrtTensor(x),
      extra: await npToOrtTensor(extra),
      initial_state_0: await npToOrtTensor(state0),
      initial_state_1: await npToOrtTensor(state1),
    })

    return {
      logScores: ortToNp(output.log_scores),
      state: [ortToNp(output.state_0), ortToNp(output.state_1)]
    };
  };
}

async function npToOrtTensor(x: np.Array): Promise<ort.Tensor> {
    const shape = x.ref.shape;
    
    const data: Float32Array = await x.astype(DType.Float32).data();

    console.assert(data instanceof Float32Array)

    const result = new ort.Tensor('float32', data, shape)

    x.dispose();

    return result;
}

function ortToNp(x: ort.Tensor): np.Array {
  const result = np.array(x.data, {shape: [...x.dims]});
  x.dispose();
  return result;
}

    
const SECONDS_PER_MEASURE = 2.0;
const MEASURE_SUBDIVISION = 192;

function buildStepfile(placements: number[], steps: string[], audioName: string, description: string): string {
  const stepfile: [string, string][] = []

  const add = (key: string, value: string) => {
    stepfile.push([key, value]);
  };

  const musicEntry = audioName;

  add('VERSION', '0.83')
  add('TITLE', 'unknown')
  add('SUBTITLE', '')
  add('ARTIST', 'PumpItUpConvolutionVWeb0')
  add('TITLETRANSLIT', '')
  add('SUBTITLETRANSLIT', '')
  add('ARTISTTRANSLIT', '')
  add('GENRE', '')
  add('CREDIT', '')
  add('MUSIC', musicEntry)
  add('BANNER', '')
  add('BACKGROUND', '')
  add('CDTITLE', '')
  add('SAMPLESTART', '0.000000')
  add('SAMPLELENGTH', '0.000000')
  add('SELECTABLE', 'YES')
  add('OFFSET', (-placements[0]).toString())
  add('BPMS', '0.000000=120.0000')
  add('STOPS', '')
  add('BGCHANGES', '')
  add('FGCHANGES', '')
  add('NOTEDATA', '')

  add('STEPSTYPE', 'pump-single');
  add('DESCRIPTION', description);
  add('DIFFICULTY', 'Edit');
  add('METER', '15');
  add('RADARVALUES', '0,0,0,0,0');

  const notesPerMeasure = new Map<number, [number, string][]>();

  for (let i = 0; i < placements.length; i++) {
    const placement = placements[i];
    const step = steps[i];

    const measure = Math.trunc(placement / SECONDS_PER_MEASURE);

    if (!notesPerMeasure.has(measure)) {
      notesPerMeasure.set(measure, []);
    }

    notesPerMeasure.get(measure)?.push([placement, step]);
  }

  const measureBlocks = [];

  const measureCount = [...notesPerMeasure.keys()].reduce((a, b) => a > b ? a : b);

  for (let measure = 0; measure < measureCount; measure++) {
    const notes = notesPerMeasure.get(measure) ?? [];
    const measureBlock = absoluteStepsToMeasureBlock(notes, measure);
    measureBlocks.push(measureBlock);
  }

  add('NOTES',
    '\n' +

    (measureBlocks.map(block => block.join('\n'))).join('\n,\n')

    + '\n'
  )

  return stepfile.map(x => writeMSDEntry(x)).join('\n');
}

function writeMSDEntry(entry: string[]): string {
  return `#${entry.join(':')};`;
}


function absoluteStepsToMeasureBlock(steps: [number, string][], measureNumber: number): string[] {
  const stepsPerSubdivision = new Map<number, string>();

  for (const [absoluteTime, step] of steps) {
    const measureTime = absoluteTime / SECONDS_PER_MEASURE;

    const measureOffset = measureTime - measureNumber;

    console.assert(0 <= measureOffset);
    console.assert(measureOffset < 1);

    const subdivision = Math.round(measureOffset * MEASURE_SUBDIVISION);

    if (stepsPerSubdivision.has(subdivision)) {
        console.warn('WARNING! Multiple steps in same subdivision', subdivision)
    }

    stepsPerSubdivision.set(subdivision, step);
  }

  const result = [];
  for (let i = 0; i < MEASURE_SUBDIVISION; i++) {
    const step = stepsPerSubdivision.get(i) ?? '00000';

    result.push(step);
  }

  return result;
}


export class Cache<T> {
  value: T | null = null

  async getOrRun(fn: () => Promise<T>): Promise<T> {
    if (this.value != null) {
      return this.value;
    } else {
      const result = await fn();
      this.value = result;
      return result;
    }
  }
}
