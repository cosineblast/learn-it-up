
import { expect, test } from 'vitest';
import { computeFeatureSum, linearizeFeatures } from './model';

test('linearizeFeatures works for basic examples', () => {
  const result = linearizeFeatures([
    [new Float32Array([1.0, 2.0]), new Float32Array([3.0, 4.0])],
    [new Float32Array([5.0, 6.0]), new Float32Array([7.0, 8.0])]
  ]);

  const expected = new Float32Array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

  expect(result).toEqual(expected);
});

test('linearizeFeatures preserves sum of computeFeatureSum', () => {


  const input = [
    [new Float32Array([1.0, 2.0]), new Float32Array([3.0, 4.0])],
    [new Float32Array([5.0, 6.0]), new Float32Array([7.0, 8.0])]
  ];

  const linearized = linearizeFeatures(input);
  const expectedSum = linearized.reduce((a, b) => a + b);

  expect(computeFeatureSum(input)).toEqual(expectedSum);
});
