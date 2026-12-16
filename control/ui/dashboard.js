"use strict";

(() => {
  const root = "/api/dashboard";
  const workflows = byId("workflow");
  const configFiles = byId("config-file");
  const configText = byId("config-content");
  const log = byId("workflow-log");
  const pages = [...document.querySelectorAll("[data-page]")];
  let manifest;
  let directory = "outputs";
  let currentJob = null;
  let inputs = [];
  let pollTimer;
  let setupLoaded = false;

  function message(text = "") {
    byId("dashboard-error").textContent = text;
    byId("dashboard-error").hidden = !text;
  }

  async function action(callback) {
    message();
    try { return await callback(); }
    catch (failure) { message(failure.message); }
  }

  function renderFields() {
    const workflow = manifest.workflows.find(item => item.id === workflows.value);
    const fields = byId("workflow-fields");
    const description = byId("workflow-description");
    description.textContent = workflow.description || "";
    description.hidden = !workflow.description;
    inputs = [];
    fields.replaceChildren();
    const groups = new Map();
    for (const option of workflow.fields) {
      const label = document.createElement("label");
      let input;
      const title = option.name.replaceAll("-", " ");
      label.append(option.label || title.charAt(0).toUpperCase() + title.slice(1));
      if (option.kind === "choice" && !option.repeat) {
        input = document.createElement("select");
        if (!option.required) input.add(new Option("Default", ""));
        for (const value of option.choices) input.add(new Option(value, value));
      } else {
        input = document.createElement("input");
        input.type = { flag: "checkbox", number: option.repeat ? "text" : "number" }[option.kind] || "text";
        if (input.type === "number") input.step = option.step || "any";
        if (option.repeat) input.placeholder = option.choices.length
          ? `Comma separated: ${option.choices.join(", ")}` : "Comma separated";
        if (option.kind === "input" && !option.repeat) input.setAttribute("list", "workflow-paths");
        if (["input", "output"].includes(option.kind)) input.spellcheck = false;
        if (option.kind === "output") input.placeholder = "outputs/…";
      }
      input.required = option.required;
      if (option.default !== null) input.value = option.default;
      if (option.kind === "flag") label.classList.add("check-option");
      label.append(input);
      if (option.group && !groups.has(option.group)) {
        const group = document.createElement("fieldset");
        group.className = "workflow-fields workflow-group";
        const legend = document.createElement("legend");
        legend.textContent = option.group;
        group.append(legend);
        fields.append(group);
        groups.set(option.group, group);
      }
      (groups.get(option.group) || fields).append(label);
      inputs.push([option, input]);
    }
  }

  async function refreshManifest() {
    manifest = await api(root);
    const selected = workflows.value;
    workflows.replaceChildren(...manifest.workflows.map(item => new Option(item.name, item.id)));
    workflows.value = selected || "demo";
    if (!inputs.length) renderFields();
    const lastConfig = configFiles.value;
    configFiles.replaceChildren(new Option("Choose a configuration", ""), ...manifest.configs.map(name => new Option(name)));
    configFiles.value = lastConfig;
    await refreshPaths();
    const provider = byId("imagery-provider");
    const selection = manifest.planner_selection;
    const lastProvider = setupLoaded ? provider.value : selection.imagery;
    provider.replaceChildren(new Option("Map from flight profile", "profile"),
      ...manifest.maps.map(name => new Option(name === "esri" ? "Pune · Esri" : "Pune · Google", name)),
      new Option("Custom terrain directory", "custom"));
    if (Array.from(provider.options).some(option => option.value === lastProvider)) provider.value = lastProvider;
    if (!setupLoaded) {
      byId("mission-profile").value = selection.profile || "";
      byId("mission-terrain").value = selection.terrain_directory || "";
      setupLoaded = true;
    }
    byId("mission-profiles").replaceChildren(...manifest.configs.filter(name => name.endsWith(".json"))
      .map(name => new Option(`config/${name}`)));
    provider.onchange();
    byId("imagery-status").textContent = manifest.maps.length ? "" :
      "Choose Download Pune imagery above to install Esri or Google terrain.";
  }

  async function refreshPaths() {
    const entries = await api(`${root}/artifacts`);
    byId("workflow-paths").replaceChildren(...manifest.configs.map(name => new Option(`config/${name}`)),
      ...entries.map(entry => new Option(entry.path)));
  }

  function renderJob(job) {
    currentJob = job;
    const running = job?.state === "running";
    byId("workflow-status").textContent = job ? `${manifest.workflows.find(item => item.id === job.workflow)?.name ?? job.workflow} · ${job.state}` : "Ready";
    byId("workflow-run").disabled = running;
    byId("workflow-stop").hidden = !running;
    byId("workflow-stop").disabled = !running;
    const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 28;
    log.textContent = job?.log || (running ? "Waiting for output…" : "Workflow logs appear here.");
    if (nearBottom) log.scrollTop = log.scrollHeight;
  }

  async function updateJob() {
    clearTimeout(pollTimer);
    const previouslyRunning = currentJob?.state === "running";
    renderJob(await api(`${root}/job`));
    if (currentJob?.state === "running") pollTimer = setTimeout(() => action(updateJob), 900);
    else if (previouslyRunning) await refreshManifest();
  }

  async function browse(path) {
    const entries = await api(`${root}/artifacts?path=${encodeURIComponent(path)}`);
    directory = path;
    byId("artifact-path").textContent = path;
    byId("artifact-up").disabled = path === "outputs";
    const list = byId("artifacts");
    list.replaceChildren();
    if (!entries.length) {
      const item = document.createElement("li");
      item.textContent = "No files in this folder.";
      list.append(item);
    }
    for (const entry of entries) {
      const item = document.createElement("li");
      if (entry.directory) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = `${entry.name}/`;
        button.onclick = () => action(() => browse(entry.path));
        item.append(button);
      } else {
        const link = document.createElement("a");
        link.textContent = entry.name;
        link.href = `${root}/download?path=${encodeURIComponent(entry.path)}`;
        item.append(link);
      }
      list.append(item);
    }
  }

  async function open(page) {
    for (const tab of pages) tab.setAttribute("aria-pressed", String(tab.dataset.page === page));
    byId("new-flight").hidden = page !== "mission";
    const orbit = page === "mission" && sceneTab === "orbit";
    byId("workspace").hidden = page !== "mission" || orbit;
    byId("orbit-workspace").hidden = !orbit;
    document.body.classList.toggle("viewing-orbit", orbit);
    for (const key of ["workflows", "configuration", "artifacts"]) byId(`page-${key}`).hidden = key !== page;
    if (page === "mission") return;
    if (page === "artifacts") await browse(directory);
    else {
      await refreshManifest();
      if (page === "workflows") await updateJob();
    }
  }

  for (const tab of pages) tab.onclick = () => action(() => open(tab.dataset.page));
  byId("mission-setup").onclick = () => action(async () => {
    await open("workflows");
    byId("mission-profile").focus();
  });
  workflows.onchange = () => { message(); renderFields(); };
  byId("workflow-form").onsubmit = event => {
    event.preventDefault();
    if (byId("workflow-run").disabled) return;
    byId("workflow-run").disabled = true;
    action(async () => {
      const workflow = workflows.value;
      const values = Object.fromEntries(inputs.map(([option, input]) => [
        option.name,
        option.kind === "flag" ? input.checked : option.repeat
          ? input.value.split(",").map(item => item.trim()).filter(Boolean) : input.value.trim(),
      ]));
      try {
        const { id } = await api(`${root}/job`, { workflow, values });
        renderJob({ id, workflow, state: "running" });
        await updateJob();
      } finally {
        byId("workflow-run").disabled = currentJob?.state === "running";
      }
    });
  };
  byId("workflow-stop").onclick = () => action(async () => {
    byId("workflow-stop").disabled = true;
    try {
      await api(`${root}/stop`, { id: currentJob.id });
      await updateJob();
    } finally {
      byId("workflow-stop").disabled = currentJob?.state !== "running";
    }
  });
  byId("imagery-provider").onchange = () => {
    const custom = byId("imagery-provider").value === "custom";
    byId("mission-terrain-field").hidden = !custom;
    byId("mission-terrain").required = custom;
  };
  byId("imagery-form").onsubmit = event => {
    event.preventDefault();
    action(async () => {
      const imagery = byId("imagery-provider").value;
      await api(`${root}/planner`, { profile: byId("mission-profile").value.trim(), imagery,
        terrain_directory: imagery === "custom" ? byId("mission-terrain").value.trim() : "" });
      location.assign("/");
    });
  };

  configFiles.onchange = () => action(async () => {
    const name = configFiles.value;
    byId("config-save").disabled = true;
    byId("config-status").textContent = "";
    configText.value = "";
    if (!name) return;
    const result = await api(`${root}/config?name=${encodeURIComponent(name)}`);
    if (configFiles.value !== name) return;
    configText.value = result.content;
    byId("config-name").value = `my-${name.replace(/^dashboard-/, "")}`;
    byId("config-save").disabled = false;
  });
  configText.oninput = () => { byId("config-save").disabled = !configText.value.trim(); };
  byId("config-form").onsubmit = event => {
    event.preventDefault();
    if (byId("config-save").disabled) return;
    action(async () => {
      byId("config-save").disabled = true;
      try {
        const result = await api(`${root}/config`, { name: byId("config-name").value.trim(), content: configText.value });
        await refreshManifest();
        configFiles.value = result.name;
        byId("config-status").textContent = `Saved config/${result.name}`;
      } finally {
        byId("config-save").disabled = false;
      }
    });
  };
  byId("artifact-up").onclick = () => action(() => browse(directory.slice(0, directory.lastIndexOf("/"))));
  byId("artifact-refresh").onclick = () => action(() => browse(directory));
})();
