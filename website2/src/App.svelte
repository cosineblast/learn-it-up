<script lang="ts">
  let error: string | null = $state(null)

  let files: FileList | null = $state(null);
  let seedInput = $state('42');
  let difficultyInput = $state('16');
  let accessKeyInput = $state('');

  const VALID_DIFFICULTIES = ['2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18', '19', '20', '21', '22', '23'];
  
  function onSubmit() {
    error = null;

    if (!VALID_DIFFICULTIES.includes(difficultyInput)) {
      error = 'INVALID DIFFICULTY'
      return;
    }

    if (!/\d{1,4}/.test(seedInput)) {
      error = 'INVALID SEED'
      return;
    }

    if (accessKeyInput.trim() == '') {
      error = 'MISSING ACCESS KEY'
      return;
    }

    if (files == null) {
      error ='MISSING FILE';
      return;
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

<form onsubmit={event => {event.preventDefault(); onSubmit()}}>
  <h2> Generate Chart </h2>

  {#if error != null}
    <p> <strong class="error-text">ERROR:</strong> <strong>{error}</strong> </p>
  {/if}

  <label for="file">Music file:</label>
  <input type="file" id="file" name="file" accept=".mp3" bind:files />

  <div> <small> Max size: 16MB </small> </div>

  <div>
    <label for="difficulty">Chart difficulty</label>

    <select id="difficulty" name="difficulty" bind:value={difficultyInput}>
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
    <input type="number" id="seed" name="seed" min="1" max="9999" bind:value={seedInput} />
  </div>

  <div>
    <label for="key">Access Key:</label>
    <input type="text" id="key" name="key" bind:value={accessKeyInput}/>
  </div>

  <button>Generate</button>
</form>
