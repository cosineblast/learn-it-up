
import {numpy as np, nn, DType} from '@jax-js/jax';


// this is a constant in the architecture itself.
export const CONTEXT_RADIUS = 7

const FRAMES_PER_SECOND = 100;

export function continousCheckSum(array: np.Array): number {
  const flat = array.flatten();
  const n = flat.ref.shape[0];
  
  return np.sum(flat.mul(np.cos(np.arange(n)))).item() / Math.sqrt(n);
}

// returns a nest jagged array of floatArrays (channel x time x frequency) and returns a single
// array with all elements, assuming consistent sizes in the jagged arrays.
function linearizeFeatures(features: Float32Array[][]): Float32Array {
  const length = features.length * features[0].length * features[0][0].length;
  const array = new Float32Array(length);

  let k = 0;
  
  for (let c = 0; c < features.length; c++) {
    for (let i = 0; i < features[0].length; i++) {
      for (let j = 0; j < features[0][0].length; j++) {
        array[k] = features[c][i][j];
        k += 1;
      }
    }
  }

  console.assert(k == length, 'Expected features jagged array to have consistent lengths.')

  return array;
}

// converts jagged array of features (channel x time x frequency) to a frequency
// tensor of shape (time x frequency x channel)
export function featuresToTensor(features: Float32Array[][]): np.Array {
  const linearized = linearizeFeatures(features);

  const shape = [features.length, features[0].length, features[0][0].length];

  return np.array(linearized, {shape}).transpose([1, 2, 0]);
}

// array, offset, size
export type FeatureView = {features: np.Array, offset: number, len: number};
     
// see original implemetation loading.prepare_features for details
export function prepareFeatures(features: np.Array): FeatureView {
  const n = features.ref.shape[0];
  
  const normalized = (features.sub(np.mean(features.ref, 0))).div(np.std(features.ref, 0))

  const defaultValue = np.min(normalized.ref, 0);

  const padding = np.tile(defaultValue.reshape([1, 80, 3]), [CONTEXT_RADIUS, 1, 1]);

  const padded = np.concatenate([padding.ref, normalized, padding.ref]);

  return {features: padded, offset: CONTEXT_RADIUS, len: n};
}

// see original implemetation loading.get_all_song_context_features for details
// last_frame is inclusive
export function getAllSongContextFeatures(featureView: FeatureView, first_frame: number, last_frame: number, upshape: boolean = false): np.Array {
  const {features, offset, len: _len} = featureView;
  
  const frameIndices = np.arange(first_frame, last_frame+1).add(offset);
  const totalFrames = frameIndices.shape[0];

  const contextIndices =
    np.tile(np.arange(-CONTEXT_RADIUS, CONTEXT_RADIUS+1), [totalFrames, 1])
    .transpose([1, 0])
    .add(frameIndices);

  const frameFeatures = np.take(features, contextIndices, 0).transpose([1, 0, 2, 3]);

  return upshape ? frameFeatures.reshape([1, ...frameFeatures.ref.shape]) : frameFeatures;
}

export type OnsetModelFn = (x: np.Array, difficulty: np.Array) => Promise<np.Array>;

export async function runOnsetModel(data: np.Array, model: OnsetModelFn, difficulty: number, threshold: number): Promise<number[]> {

  const features = prepareFeatures(data);

  const frameFeatures = getAllSongContextFeatures(features, 0, features.len-1, true);

  const difficultyTile = nn.oneHot(np.array([difficulty-1], {dtype: DType.Int32}), 25);
  const difficulties = np.tile(difficultyTile, [frameFeatures.ref.shape[0], 1])

  const logScores = await model(frameFeatures, difficulties);

  const flatLogScores = logScores.flatten()

  const scores = nn.sigmoid(flatLogScores);

  const window = hamming(5);

  const onsets = np.convolve(scores.ref, window, 'same');

  const maxima = argrelextrema(onsets, np.greaterEqual);

  return maxima
    .filter(onset => scores.ref.slice(onset).item() > threshold)
    .map(onset => onset / FRAMES_PER_SECOND);
}

export function argrelextrema(data: np.Array, comparator: NpComparator, order = 1): number[] {
  const n = data.ref.shape[0];

  const results = boolrelextrema(data, comparator, order);

  return np.where(results, np.arange(n), -1).js().filter((x: number) => x >= 0)
}

type NpComparator = (x: np.Array, y: np.Array) => np.Array;

// uses mode='clip'
function boolrelextrema(data: np.Array, comparator: NpComparator, order = 1) {
  console.assert(order >= 1);

  const dataLen = data.ref.shape[0];
  const locs = np.arange(0, dataLen);

  let results = np.ones(data.ref.shape, {dtype: DType.Bool});

  const main = np.take(data, clipIndices(locs.ref, dataLen));

  for (let shift = 1; shift < order+1; shift++) {
    const plus = np.take(data, clipIndices(locs.ref.add(shift), dataLen));
    const minus = np.take(data, clipIndices(locs.ref.sub(shift), dataLen));

    results = np.logicalAnd(results, comparator(main.ref, plus));
    results = np.logicalAnd(results, comparator(main.ref, minus));

    if (!np.any(results.ref).item()) {
      return results;
    }
  }

  return results;
}

export function clipIndices(indices: np.Array, limit: number): np.Array {
  const tooBig = indices.ref.greaterEqual(limit);
  const tooSmall = indices.ref.less(0);

  const fixedBig = np.where(tooBig, limit-1, indices);
  const fixed = np.where(tooSmall, 0, fixedBig);

  return fixed;
}

export function hamming(M: number): np.Array {
  if (M == 1) {
    return np.array([1.0]);
  }

  const n = np.arange(M).astype(DType.Float32);

  return np.array(0.54).sub(np.array(0.46).mul(np.cos(n.mul(2 * Math.PI).div(M-1))));
}
