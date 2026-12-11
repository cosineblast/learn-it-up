<script lang="ts">
  import { AudioFeatureLoader, FFmpegWrapper }  from './audio';
  import ort from 'onnxruntime-web';
  import * as core from './core';
  
  let errorStatusState: string | null = $state(null)

  let filesState: FileList | null = $state(null);
  let seedState = $state('42');
  let difficultyState = $state('16');

  let generatingState = $state(false);

  let statusState = $state('');

  const ffmpeg = new FFmpegWrapper();

  async function onSubmit() {
    const featureLoader = new AudioFeatureLoader();

    const result = await core.submit({
      fetchOnsetModel: async () => {
        const session = await ort.InferenceSession.create('/website_onset_model.onnx');

        return core.ortOnsetModelFn(session)
      },
      fetchSelectionModel: async () => {
        const session = await ort.InferenceSession.create('/website_selection_model.onnx');

        return core.ortSelectionModelFn(session);
      },
      fetchThresholds: async () =>  {
        const thresholds = await fetch('/thresholds.json').then(it => it.json()).then(it => new Map(Object.entries(it)));
        // TODO: zod
        console.log({thresholds});
        return thresholds as Map<string, number>;
      }
        ,
      setGenerating: (value) => generatingState = value,
      setStatus: (value) => statusState = value,
      prepareFFmpeg: () => ffmpeg.load(),
      runFFmpeg: async (bytes) => bytes,//ffmpeg.convertAudioInput(bytes),
      loadFeatures: (bytes, onUpdate) => featureLoader.run(bytes, onUpdate)
    },
    {
      files: filesState,
      seed: seedState,
      difficulty: difficultyState
    })

    if (result.errorStatus) {
      errorStatusState = result.errorStatus;
    }
  }

</script>


<h1> Learn it Up - PumpGen </h1>
This is the early access UI page for the Learn it Up chart generation project. Some important things to consider:

<ul>
  <li>This is a very early prototype.</li>
  <li>This is a VERY early prototype.</li>
  <li>Difficulty generation is only approximate.</li>
  <li>Yes, it is THAT slow.</li>
  <li>Yes, it is THAT bad (in this prototype).</li>
  <li>If you get timeouts, try shorter songs.</li>
  <li>Current model version name: Early Despair </li>

  <!--
  <li>Step placement is per-frame, not per-beat</li>
  <li>Step placement is per-frame, not per-beat</li> -->
</ul>

<form onsubmit={async (event) => {event.preventDefault(); await onSubmit();}}>
  <h2> Generate Chart </h2>

  {#if errorStatusState != null}
    <p> <strong class="error-text">ERROR:</strong> <strong>{errorStatusState}</strong> </p>
  {/if}

  {#if statusState != ''}
    <p> <strong>{statusState}</strong> </p>
  {/if}

  <label for="file">Music file:</label>
  <input type="file" id="file" name="file" accept=".mp3" bind:files={filesState} />

  <div> <small> Max size: 16MB, Max duration: 3 minutes </small> </div>

  <div>
    <label for="difficulty">Chart difficulty</label>

    <select id="difficulty" name="difficulty" bind:value={difficultyState}>
      <option value="2">S2</option>
      <option value="3">S3</option>
      <option value="4">S4</option>
      <option value="5">S5</option>
      <option value="6">S6</option>
      <option value="7">S7</option>
      <option value="8">S8</option>
      <option value="9">S9</option>
      <option value="10">S10</option>
      <option value="11">S11</option>
      <option value="12">S12</option>
      <option value="13">S13</option>
      <option value="14">S14</option>
      <option value="15">S15</option>
      <option value="16">S16</option>
      <option value="17">S17</option>
      <option value="18">S18</option>
      <option value="19">S19</option>
      <option value="20">S20</option>
      <option value="21">S21</option>
      <option value="22">S22</option>
      <option value="23">S23</option>
    </select>
  </div>

  <div>
    <label for="seed">Seed:</label>
    <input type="number" id="seed" name="seed" min="1" max="9999" bind:value={seedState} />
  </div>

  <button disabled={generatingState}>Generate</button>

</form>
