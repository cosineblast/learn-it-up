
import { expect, test } from 'vitest';
import * as model from './model';
import {numpy as np, random as nprandom} from '@jax-js/jax';

test('featuresToTensor works with basic example', () => {
  const input = [
    [new Float32Array([1]), new Float32Array([2]), new Float32Array([3])],
    [new Float32Array([4]), new Float32Array([5]), new Float32Array([6])]
  ];
  
  const result = model.featuresToTensor(input);

  expect(result.shape).toEqual([3, 1, 2]);

  for (let c = 0; c < input.length; c++) {
    for (let i = 0; i < input[0].length; i++) {
      for (let j = 0; j < input[0][0].length; j++) {
        expect(result.ref.slice(i, j, c).item()).toEqual(input[c][i][j]);
      }
    }
  }
});

test('prepareFeatures returns properly sized arrays', () => {
  const input = np.zeros([10, 80, 3]);

  const {features, offset, len} = model.prepareFeatures(input);

  expect(features.shape).toEqual([model.CONTEXT_RADIUS * 2 + input.shape[0], input.shape[1], input.shape[2]]);
});

test('continuousHash return expected values', () => {
  const result1 = model.continousCheckSum(np.array([0, 1, 2, 3, 4]));
  const result2 = model.continousCheckSum(np.array([4, 3, 2, 1, 0]));

  // computed from python implementation
  expect(result1).toBeCloseTo(-2.6280700764082567, 5);
  expect(result2).toBeCloseTo(1.698794842613431, 5);
});

test('hamming returns expected values', () => {
  expect(model.hamming(1).js()).toEqual([expect.closeTo(1.0)]);
  expect(model.hamming(2).js()).toEqual([expect.closeTo(0.08), expect.closeTo(0.08)]);

  expect(model.continousCheckSum(model.hamming(5))).toBeCloseTo(-0.2823129867087128);
  expect(model.continousCheckSum(model.hamming(10))).toBeCloseTo(-0.04619767838179934);
  expect(model.continousCheckSum(model.hamming(20))).toBeCloseTo(0.01835610902535285);
});

test('clipIndices returns input itself if ok', () => {
  const result = model.clipIndices(np.array([0,2,1,2]), 3);

  const expected = np.array([0, 2, 1, 2]);

  expect(distance(result, expected)).toBeLessThan(0.001);
});


test('clipIndices clips indices too big', () => {
  const result = model.clipIndices(np.array([0,2,1,3,0,4]), 3);

  const expected = np.array([0, 2, 1, 2, 0, 2]);

  expect(np.linalg.norm(result.sub(expected)).item()).toBeLessThan(0.001);
});

test('clipIndices clips indices too small', () => {
  const result = model.clipIndices(np.array([0,2,1,-1,1,2]), 3);

  const expected = np.array([0, 2, 1, 0, 1, 2]);

  expect(np.linalg.norm(result.sub(expected)).item()).toBeLessThan(0.001);
});

test('argrelextrema works', () => {

  const x = np.array([2, 1, 2, 3, 2, 0, 1, 0]);

  const expected = [3, 6];

  expect(model.argrelextrema(x, np.greater)).toEqual(expected);
});

test('getAllSongContextFeatures returns properly sized arrays', () => {
  const n = 30;
  
  const input = np.zeros([n, 80, 3]);

  const prepared = model.prepareFeatures(input);

  const tensor = model.getAllSongContextFeatures(prepared, 0, n-1, true);

  expect(tensor.shape).toEqual([1, n, 15, 80, 3]);
});


test('running onset model works with dummy function', async () => {
  const n = 50;
  
  const data = np.ones([n, 80, 3]);

  const key = nprandom.key(1234);
  
  const fn = async (x: np.Array, difficulty: np.Array) => {
    expect(x.shape).toEqual([1, n, 15, 80, 3]);
    expect(difficulty.shape).toEqual([1, 25]);
    
    return nprandom.normal(key, [n]);
  }

  await model.runOnsetModel(data, fn, 16, 0.5);
});

function distance(a: np.Array, b: np.Array): number {
  return np.linalg.norm(a.sub(b)).item();
}

