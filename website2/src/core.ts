
import { type UpdateStatus } from './audio_util';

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

interface SubmitResult {
  errorStatus?: string | undefined,
}

interface SubmitIO {
  setGenerating: (generating: boolean) => void,
  setStatus: (status: string) => void
  prepareFFmpeg: () => Promise<void>,
  runFFmpeg: (input: Uint8Array<ArrayBuffer>) => Promise<Uint8Array<ArrayBuffer>>
  loadFeatures: (bytes: Uint8Array<ArrayBuffer>, onUpdate: (status: UpdateStatus) => void) => Promise<Float32Array[][]>
}

export async function submit(io: SubmitIO, rawInput: RawInput): Promise<SubmitResult> {
  let result = validate(rawInput);

  if (result.status == 'error') {
    return { errorStatus: result.message };
  }

  io.setGenerating(true);

  const input = result.value;
  const file = input.file;

  io.setStatus('Reading input file...');
  const fileBytes = await file.bytes();

  io.setStatus('Loading ffmpeg...');
  await io.prepareFFmpeg();
  io.setStatus('ffmpeg loaded!');

  io.setStatus('Running ffmpeg...');
  const data = await io.runFFmpeg(fileBytes);

  io.setStatus('Loading features...');

  const features = await io.loadFeatures(data, info => {
    io.setStatus(`[${info.channel + 1}/3] (${info.current + 1}/${info.total})`);
  });
  console.log('Feature sum:', computeFeatureSum(features));

  io.setStatus('ok!');

  io.setGenerating(false);

  return {};
}

function computeFeatureSum(arrays: Float32Array[][]): number {
  let result = 0;

  for (let c = 0; c < arrays.length; c++) {
    for (let i = 0; i < arrays[c].length; i++) {
      for (let j = 0; j < arrays[c][i].length; j++) {
        result += arrays[c][i][j];
      }
    }
  }

  return result;
}
