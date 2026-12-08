"use strict";

(() => {
  const byId = (id) => document.getElementById(id);
  const form = byId("prediction-form");
  const versionInput = byId("model-version");
  const message = byId("result-message");
  const outputPanel = byId("output-panel");
  const predictButton = byId("predict-button");
  const compareButton = byId("compare-button");
  const metadataButton = byId("metadata-button");
  let running = false;

  function selectedVersion() {
    if (versionInput.value !== "v1" && versionInput.value !== "v2") {
      throw new Error("Choose model version v1 or v2.");
    }
    return versionInput.value;
  }

  function numberInput(id, label, min, max, integer) {
    const input = byId(id);
    const value = input.valueAsNumber;
    if (input.value.trim() === "" || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
      input.focus();
      throw new Error(`${label} must be ${integer ? "a whole number" : "a number"} between ${min} and ${max}.`);
    }
    return value;
  }

  function readInstance() {
    const contract = byId("contract-monthly").value;
    if (contract !== "true" && contract !== "false") {
      throw new Error("Choose a valid contract type.");
    }
    return {
      tenure_months: numberInput("tenure-months", "Tenure", 0, 120, true),
      monthly_spend: numberInput("monthly-spend", "Monthly spend", 0, 500, false),
      support_tickets: numberInput("support-tickets", "Support tickets", 0, 20, true),
      usage_minutes: numberInput("usage-minutes", "Usage", 0, 10000, false),
      contract_monthly: contract === "true"
    };
  }

  async function requestJson(endpoint, options = {}) {
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 15000);
    try {
      const response = await fetch(endpoint, {
        ...options,
        headers: { Accept: "application/json", ...options.headers },
        mode: "same-origin",
        credentials: "omit",
        redirect: "error",
        cache: "no-store",
        signal: controller.signal
      });
      if (!response.ok) {
        if (response.status === 422 || response.status === 400) {
          throw new Error("The API rejected this scenario. Check the input values and try again.");
        }
        throw new Error(`The local API returned HTTP ${response.status}. Check that the service and model artifacts are available.`);
      }
      const contentType = response.headers.get("content-type") || "";
      if (!contentType.includes("application/json")) {
        throw new Error("The local API returned an unexpected response format.");
      }
      return await response.json();
    } catch (error) {
      if (error.name === "AbortError") {
        throw new Error("The local API did not respond within 15 seconds. Try again after checking the service.");
      }
      if (error instanceof TypeError || error instanceof SyntaxError) {
        throw new Error("Could not read a valid response from the local API. Open this demo through the running ModelPort service.");
      }
      throw error;
    } finally {
      window.clearTimeout(timeout);
    }
  }

  function validatePrediction(data, expectedVersion) {
    const prediction = data?.predictions?.[0];
    if (data?.model_version !== expectedVersion || typeof data.model_sha256 !== "string" || !/^[a-f0-9]{64}$/i.test(data.model_sha256) || !Array.isArray(data.predictions) || data.predictions.length !== 1 || !prediction || typeof prediction.churn_probability !== "number" || !Number.isFinite(prediction.churn_probability) || prediction.churn_probability < 0 || prediction.churn_probability > 1 || !["at_risk", "lower_risk"].includes(prediction.label)) {
      throw new Error("The API response did not match the prediction contract. No score has been displayed.");
    }
    return data;
  }

  function clearResults() {
    for (const version of ["v1", "v2"]) {
      byId(`card-${version}`).classList.remove("has-result", "is-at-risk", "is-lower-risk");
      byId(`probability-${version}`).textContent = "—%";
      byId(`label-${version}`).textContent = "Awaiting run";
      byId(`progress-${version}`).value = 0;
      byId(`progress-${version}`).setAttribute("aria-valuetext", "Not run");
      byId(`hash-${version}`).textContent = "Available after inference";
    }
  }

  function renderPrediction(data) {
    const version = data.model_version;
    const prediction = data.predictions[0];
    const percentage = `${(prediction.churn_probability * 100).toFixed(1)}%`;
    const risk = prediction.label === "at_risk";
    byId(`card-${version}`).classList.add("has-result", risk ? "is-at-risk" : "is-lower-risk");
    byId(`probability-${version}`).textContent = percentage;
    byId(`label-${version}`).textContent = risk ? "At risk" : "Lower risk";
    byId(`progress-${version}`).value = prediction.churn_probability;
    byId(`progress-${version}`).setAttribute("aria-valuetext", percentage);
    byId(`hash-${version}`).textContent = data.model_sha256;
  }

  async function runPrediction(compare) {
    if (running) return;
    message.classList.remove("error");
    let version;
    let instance;
    try {
      version = selectedVersion();
      instance = readInstance();
    } catch (error) {
      message.textContent = error.message;
      message.classList.add("error");
      return;
    }
    running = true;
    predictButton.disabled = true;
    compareButton.disabled = true;
    for (const field of form.elements) {
      if (field.tagName === "INPUT" || field.tagName === "SELECT") field.disabled = true;
    }
    outputPanel.setAttribute("aria-busy", "true");
    clearResults();
    message.textContent = compare ? "Running the same scenario through v1 and v2…" : `Running model ${version}…`;
    const versions = compare ? ["v1", "v2"] : [version];
    try {
      const results = await Promise.all(versions.map(async (modelVersion) => {
        const data = await requestJson("/v1/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ model_version: modelVersion, instances: [instance] })
        });
        return validatePrediction(data, modelVersion);
      }));
      for (const data of results) renderPrediction(data);
      message.textContent = compare ? "Comparison complete. Both versions received exactly the same input." : `Prediction complete for ${version}. The other version has not been run.`;
    } catch (error) {
      message.textContent = error.message || "The prediction could not be completed. Check the local API and try again.";
      message.classList.add("error");
    } finally {
      running = false;
      predictButton.disabled = false;
      compareButton.disabled = false;
      for (const field of form.elements) {
        if (field.tagName === "INPUT" || field.tagName === "SELECT") field.disabled = false;
      }
      outputPanel.setAttribute("aria-busy", "false");
    }
  }

  form.addEventListener("submit", (event) => {
    event.preventDefault();
    runPrediction(false);
  });
  compareButton.addEventListener("click", () => runPrediction(true));
  form.addEventListener("input", () => {
    if (running) return;
    clearResults();
    message.classList.remove("error");
    message.textContent = "Scenario changed. Run a new prediction to update the result.";
  });
  versionInput.addEventListener("change", () => {
    byId("model-metadata").textContent = "Model selection changed. Load its model card to inspect this version.";
  });
  metadataButton.addEventListener("click", async () => {
    metadataButton.disabled = true;
    const metadata = byId("model-metadata");
    try {
      const version = selectedVersion();
      metadata.textContent = `Loading model ${version} metadata…`;
      // Both endpoints are fixed same-origin paths; user input never becomes a URL.
      const data = version === "v1" ? await requestJson("/v1/models/v1") : await requestJson("/v1/models/v2");
      metadata.textContent = JSON.stringify(data, null, 2).slice(0, 20000);
    } catch (error) {
      metadata.textContent = error.message || "Model metadata could not be loaded.";
    } finally {
      metadataButton.disabled = false;
    }
  });

  async function checkHealth() {
    const status = byId("api-status");
    try {
      await requestJson("/health");
      status.textContent = "Local API reachable";
      status.classList.add("is-online");
    } catch {
      status.textContent = "Local API unavailable";
      status.classList.add("is-offline");
    }
  }
  checkHealth();
})();
