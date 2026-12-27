(() => {
  const $ = (id) => document.getElementById(id);

  let currentProject = "voz_alvo";
  let lastJobStatus = null;
  let modelsCache = [];
  let convertAudioBlob = null;
  let convertAudioName = "gravacao.webm";
  let mediaRecorder = null;
  let recordChunks = [];
  let recordInterval = null;
  let recordSeconds = 0;

  // ------------------------------------------------------------------
  // Toast notifications
  // ------------------------------------------------------------------
  let toastTimer = null;
  function showToast(msg, type = "info") {
    const el = $("toast");
    el.textContent = msg;
    el.className = `toast ${type}`;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 4500);
  }

  function formatDuration(sec) {
    const s = Math.max(0, Number(sec) || 0);
    if (s < 60) return `${s.toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const rem = Math.round(s % 60);
    return `${m}m ${String(rem).padStart(2, "0")}s`;
  }

  function sanitizeName(str) {
    return (str || "").trim().replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^[_-]+|[_-]+$/g, "");
  }

  // ------------------------------------------------------------------
  // Tabs
  // ------------------------------------------------------------------
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
      if (target === "convert" || target === "models") {
        loadModelsAndOutputs();
      }
    });
  });

  // ------------------------------------------------------------------
  // System / GPU telemetry
  // ------------------------------------------------------------------
  async function pollSystem() {
    try {
      const res = await fetch("/api/system");
      if (!res.ok) return;
      const d = await res.json();
      const vramUsed = (d.vram_used_mb / 1024).toFixed(1);
      const vramTot = (d.vram_total_mb / 1024).toFixed(1);
      $("gpuText").textContent = `${d.gpu_name} • ${vramUsed}/${vramTot} GB VRAM • ${d.gpu_util}%`;
    } catch {
      // ignore transient network errors
    }
  }

  // ------------------------------------------------------------------
  // Projects & File lists
  // ------------------------------------------------------------------
  async function loadProjectsDropdown() {
    try {
      const res = await fetch("/api/projects");
      if (!res.ok) return;
      const { projects } = await res.json();
      const sel = $("projectSelect");
      const prev = sel.value;
      sel.innerHTML = "";
      const optNew = document.createElement("option");
      optNew.value = "";
      optNew.textContent = "— Selecionar projeto —";
      sel.appendChild(optNew);

      projects.forEach((p) => {
        const opt = document.createElement("option");
        opt.value = p.name;
        opt.textContent = `${p.name} (${p.raw.length} bruto • ${formatDuration(p.dataset_total_duration)} limpo)`;
        sel.appendChild(opt);
      });

      if (projects.some((p) => p.name === currentProject)) {
        sel.value = currentProject;
      } else if (prev && projects.some((p) => p.name === prev)) {
        sel.value = prev;
      }
    } catch {
      // ignore
    }
  }

  async function loadProjectFiles(name) {
    const clean = sanitizeName(name);
    if (!clean) return;
    currentProject = clean;
    try {
      const res = await fetch(`/api/projects/${encodeURIComponent(clean)}`);
      if (!res.ok) return;
      const data = await res.json();
      renderFileList("rawFilesList", data.raw, clean, "raw", "Nenhum arquivo enviado neste projeto ainda.");
      renderFileList(
        "datasetFilesList",
        data.dataset,
        clean,
        "dataset",
        'Clique em "Só Preparar Áudios" ou "Executar Tudo" para gerar os arquivos limpos e normalizados.'
      );

      $("rawCount").textContent = String(data.raw.length);
      $("rawDuration").textContent = formatDuration(data.raw_total_duration);
      $("datasetCount").textContent = String(data.dataset.length);
      $("datasetDuration").textContent = formatDuration(data.dataset_total_duration);

      const badge = $("durationBadge");
      const dur = data.dataset_total_duration;
      badge.textContent = `${formatDuration(dur)} de áudio limpo`;
      badge.className = "badge";
      if (dur >= 180) {
        badge.classList.add("ok");
      } else if (dur > 0) {
        badge.classList.add("warn");
      }
    } catch {
      // ignore
    }
  }

  function renderFileList(containerId, items, projectName, stage, emptyText) {
    const wrap = $(containerId);
    wrap.innerHTML = "";
    if (!items || items.length === 0) {
      wrap.className = "file-list empty-state";
      wrap.textContent = emptyText;
      return;
    }
    wrap.className = "file-list";

    items.forEach((item) => {
      const card = document.createElement("div");
      card.className = "file-item";

      const top = document.createElement("div");
      top.className = "file-item-top";

      const nameEl = document.createElement("div");
      nameEl.className = "file-name";
      nameEl.textContent = item.name;

      const actions = document.createElement("div");
      actions.className = "file-actions";

      const meta = document.createElement("span");
      meta.className = "file-meta";
      meta.textContent = `${formatDuration(item.duration)} • ${item.size_mb} MB`;

      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-ghost btn-sm";
      delBtn.type = "button";
      delBtn.textContent = "Excluir";
      delBtn.addEventListener("click", async () => {
        const res = await fetch(
          `/api/projects/${encodeURIComponent(projectName)}/files/${stage}/${encodeURIComponent(item.name)}`,
          { method: "DELETE" }
        );
        if (res.ok) {
          showToast(`Removido: ${item.name}`, "ok");
          loadProjectFiles(projectName);
          loadProjectsDropdown();
        }
      });

      actions.append(meta, delBtn);
      top.append(nameEl, actions);

      const audio = document.createElement("audio");
      audio.controls = true;
      audio.preload = "none";
      audio.src = `${item.url}?t=${Date.now()}`;

      card.append(top, audio);
      wrap.appendChild(card);
    });
  }

  $("projectSelect").addEventListener("change", (e) => {
    if (e.target.value) {
      $("projectName").value = e.target.value;
      loadProjectFiles(e.target.value);
    }
  });

  $("projectName").addEventListener("change", (e) => {
    const clean = sanitizeName(e.target.value);
    if (clean) {
      e.target.value = clean;
      loadProjectFiles(clean);
    }
  });

  $("btnRefreshProject").addEventListener("click", () => {
    loadProjectsDropdown();
    loadProjectFiles($("projectName").value);
  });

  // ------------------------------------------------------------------
  // Multi-file Drag & Drop Upload with XHR progress
  // ------------------------------------------------------------------
  function uploadFiles(fileList) {
    if (!fileList || fileList.length === 0) return;
    const proj = sanitizeName($("projectName").value);
    if (!proj) {
      showToast("Informe um nome válido para o projeto (letras, números, _ ou -).", "error");
      return;
    }
    $("projectName").value = proj;

    const form = new FormData();
    Array.from(fileList).forEach((f) => form.append("files", f));

    const wrap = $("uploadProgressWrap");
    const bar = $("uploadProgressBar");
    const txt = $("uploadProgressText");
    wrap.classList.remove("hidden");
    bar.style.width = "0%";
    txt.textContent = `Enviando ${fileList.length} arquivo(s)... 0%`;

    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/projects/${encodeURIComponent(proj)}/upload`);
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        bar.style.width = `${pct}%`;
        txt.textContent = `Enviando ${fileList.length} arquivo(s)... ${pct}%`;
      }
    };
    xhr.onload = () => {
      wrap.classList.add("hidden");
      $("rawFileInput").value = "";
      if (xhr.status >= 200 && xhr.status < 300) {
        const resp = JSON.parse(xhr.responseText);
        showToast(`${resp.uploaded.length} arquivo(s) enviado(s) para '${proj}'.`, "ok");
        loadProjectFiles(proj);
        loadProjectsDropdown();
      } else {
        let detail = "Erro no upload.";
        try {
          detail = JSON.parse(xhr.responseText).detail || detail;
        } catch {}
        showToast(detail, "error");
      }
    };
    xhr.onerror = () => {
      wrap.classList.add("hidden");
      showToast("Falha de conexão durante o upload.", "error");
    };
    xhr.send(form);
  }

  $("rawFileInput").addEventListener("change", (e) => uploadFiles(e.target.files));

  const dz = $("rawDropzone");
  ["dragenter", "dragover"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
    });
  });
  dz.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) {
      uploadFiles(e.dataTransfer.files);
    }
  });

  // ------------------------------------------------------------------
  // Sliders & Presets
  // ------------------------------------------------------------------
  function bindRange(id, outId, fmt) {
    const el = $(id);
    const update = () => {
      $(outId).textContent = fmt(el.value);
    };
    el.addEventListener("input", update);
    update();
  }

  bindRange("denoiseStrength", "denoiseStrengthVal", (v) => `${v} dB`);
  bindRange("targetLufs", "targetLufsVal", (v) => `${v} LUFS`);
  bindRange("highpassHz", "highpassHzVal", (v) => `${v} Hz`);
  bindRange("convPitch", "convPitchVal", (v) => `${Number(v) > 0 ? "+" : ""}${v} semitons`);
  bindRange("convIndexRate", "convIndexRateVal", (v) => Number(v).toFixed(2));
  bindRange("convProtect", "convProtectVal", (v) => Number(v).toFixed(2));
  bindRange("convVolumeEnv", "convVolumeEnvVal", (v) => Number(v).toFixed(2));

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-preset]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const p = btn.dataset.preset;
      if (p === "music") {
        $("vocalModel").value = "mel_roformer";
        $("dereverbModel").value = "off";
        $("denoiseMode").value = "deepfilter";
        $("denoiseStrength").value = "14";
        $("targetLufs").value = "-16";
        $("highpassHz").value = "75";
        $("trimSilence").checked = true;
      } else if (p === "noisy") {
        $("vocalModel").value = "off";
        $("dereverbModel").value = "soft";
        $("denoiseMode").value = "deepfilter";
        $("denoiseStrength").value = "18";
        $("targetLufs").value = "-16";
        $("highpassHz").value = "85";
        $("trimSilence").checked = true;
      } else if (p === "studio") {
        $("vocalModel").value = "off";
        $("dereverbModel").value = "off";
        $("denoiseMode").value = "off";
        $("targetLufs").value = "-16";
        $("highpassHz").value = "60";
        $("trimSilence").checked = true;
      }
      $("denoiseStrength").dispatchEvent(new Event("input"));
      $("targetLufs").dispatchEvent(new Event("input"));
      $("highpassHz").dispatchEvent(new Event("input"));
    });
  });

  $("architecture").addEventListener("change", (e) => {
    const isHsvc = e.target.value === "HSVC";
    $("vocoder").disabled = isHsvc;
    if (isHsvc) {
      $("embedderModel").value = "spin-v2";
    } else {
      $("embedderModel").value = "contentvec";
    }
  });

  $("vocoder").addEventListener("change", (e) => {
    if (e.target.value === "RefineGAN") {
      $("sampleRate").value = "32000";
    }
  });

  $("saveOnlyFinal").addEventListener("change", (e) => {
    $("saveEveryEpoch").disabled = e.target.checked;
  });

  document.querySelectorAll(".pitch-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".pitch-chip").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      $("convPitch").value = btn.dataset.pitch;
      $("convPitch").dispatchEvent(new Event("input"));
    });
  });

  // ------------------------------------------------------------------
  // Start / Stop / Poll Pipeline Jobs
  // ------------------------------------------------------------------
  async function startJob(mode) {
    const proj = sanitizeName($("projectName").value);
    if (!proj) {
      showToast("Informe um nome válido para o modelo.", "error");
      return;
    }
    $("projectName").value = proj;

    const payload = {
      project_name: proj,
      mode,
      vocal_model: $("vocalModel").value,
      dereverb_model: $("dereverbModel").value,
      denoise_mode: $("denoiseMode").value,
      denoise_strength: Number($("denoiseStrength").value),
      highpass_hz: Number($("highpassHz").value),
      target_lufs: Number($("targetLufs").value),
      trim_silence: $("trimSilence").checked,
      architecture: $("architecture").value,
      vocoder: $("vocoder").value,
      sample_rate: Number($("sampleRate").value),
      f0_method: $("f0Method").value,
      embedder_model: $("embedderModel").value,
      total_epoch: Number($("totalEpoch").value),
      save_every_epoch: Number($("saveEveryEpoch").value),
      save_only_final: $("saveOnlyFinal").checked,
      batch_size: Number($("batchSize").value),
    };

    try {
      const res = await fetch("/api/jobs/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "Não foi possível iniciar o pipeline.", "error");
        return;
      }
      showToast(`Pipeline iniciado (${mode}) para '${proj}'!`, "ok");
      renderJob(data);
      $("monitorCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
    } catch {
      showToast("Erro de comunicação com o servidor.", "error");
    }
  }

  $("btnRunFull").addEventListener("click", () => startJob("full"));
  $("btnRunPrepare").addEventListener("click", () => startJob("prepare"));
  $("btnRunTrain").addEventListener("click", () => startJob("train"));

  $("btnStopJob").addEventListener("click", async () => {
    const res = await fetch("/api/jobs/stop", { method: "POST" });
    if (res.ok) {
      showToast("Solicitação de parada enviada.", "info");
    }
  });

  function renderJob(job) {
    const badge = $("jobStatusBadge");
    const meta = $("jobMeta");
    const bar = $("jobProgressBar");
    const stepper = $("jobStepper");
    const logsEl = $("jobLogs");
    const runBtns = [$("btnRunFull"), $("btnRunPrepare"), $("btnRunTrain")];
    const stopBtn = $("btnStopJob");

    if (!job) {
      badge.className = "status-badge idle";
      badge.textContent = "Aguardando";
      stopBtn.classList.add("hidden");
      runBtns.forEach((b) => (b.disabled = false));
      return;
    }

    const running = job.status === "running";
    runBtns.forEach((b) => (b.disabled = running));
    stopBtn.classList.toggle("hidden", !running);

    const statusLabels = {
      running: "Em execução",
      completed: "Concluído",
      failed: "Erro",
      cancelled: "Cancelado",
    };
    badge.className = `status-badge ${job.status}`;
    badge.textContent = statusLabels[job.status] || job.status;

    const epochTxt = job.epoch_total > 0 ? ` • Época ${job.epoch_current}/${job.epoch_total}` : "";
    const endTxt = job.finished_at ? ` • Fim ${job.finished_at}` : "";
    meta.textContent = `Projeto: ${job.project_name} (${job.mode}) • ${job.progress}%${epochTxt} • Início ${job.started_at}${endTxt}`;
    bar.style.width = `${job.progress}%`;

    stepper.innerHTML = "";
    const icons = {
      pending: "○",
      running: "◉",
      done: "✓",
      skipped: "–",
      error: "✕",
      cancelled: "■",
    };
    (job.stages || []).forEach((st) => {
      const card = document.createElement("div");
      card.className = `step-card ${st.status}`;
      const t = document.createElement("div");
      t.className = "step-title";
      t.textContent = `${icons[st.status] || "•"} ${st.label}`;
      const d = document.createElement("div");
      d.className = "step-detail";
      d.textContent = st.detail || (st.status === "pending" ? "Aguardando" : st.status);
      card.append(t, d);
      stepper.appendChild(card);
    });

    const atBottom = logsEl.scrollTop + logsEl.clientHeight >= logsEl.scrollHeight - 40;
    const text = (job.logs || []).join("\n");
    if (logsEl.textContent !== text) {
      logsEl.textContent = text || "Aguardando saída...";
      $("logCount").textContent = `${(job.logs || []).length} linhas`;
      if (atBottom) logsEl.scrollTop = logsEl.scrollHeight;
    }

    // Refresh datasets & models automatically when a job transitions from running -> finished
    if (lastJobStatus === "running" && job.status !== "running") {
      loadProjectFiles(job.project_name);
      loadProjectsDropdown();
      loadModelsAndOutputs();
      if (job.status === "completed") {
        showToast(`Processo '${job.mode}' finalizado para '${job.project_name}'!`, "ok");
      } else if (job.status === "failed") {
        showToast(job.error || "Ocorreu um erro no pipeline.", "error");
      }
    }
    lastJobStatus = job.status;
  }

  async function pollJob() {
    try {
      const res = await fetch("/api/jobs/current");
      if (!res.ok) return;
      const { job } = await res.json();
      renderJob(job);
    } catch {
      // ignore
    }
  }

  // ------------------------------------------------------------------
  // Models, Outputs & Voice Conversion
  // ------------------------------------------------------------------
  async function loadModelsAndOutputs() {
    try {
      const res = await fetch("/api/models");
      if (!res.ok) return;
      const { models, outputs } = await res.json();
      modelsCache = models || [];

      // Populate conversion dropdown
      const sel = $("convertModelSelect");
      const prev = sel.value;
      sel.innerHTML = "";
      if (modelsCache.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "Nenhum modelo treinado ainda — treine na aba 1";
        sel.appendChild(opt);
        $("convertIndexInfo").textContent = "Treine um modelo na aba 'Dataset & Treino' para liberar a conversão.";
      } else {
        modelsCache.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.pth_path;
          opt.dataset.indexPath = m.index_path || "";
          opt.textContent = `[${m.architecture}] ${m.project} — ${m.name} (${m.size_mb} MB)${m.has_index ? " + .index" : ""}`;
          sel.appendChild(opt);
        });
        if (prev && modelsCache.some((m) => m.pth_path === prev)) {
          sel.value = prev;
        }
        updateSelectedModelIndexHint();
      }

      // Render Tab 3: Models list
      const modelsWrap = $("modelsList");
      modelsWrap.innerHTML = "";
      if (modelsCache.length === 0) {
        modelsWrap.className = "file-list empty-state";
        modelsWrap.textContent = "Nenhum modelo treinado ainda.";
      } else {
        modelsWrap.className = "file-list";
        modelsCache.forEach((m) => {
          const item = document.createElement("div");
          item.className = "file-item";
          const top = document.createElement("div");
          top.className = "file-item-top";

          const left = document.createElement("div");
          const nm = document.createElement("div");
          nm.className = "file-name";
          nm.textContent = `${m.project} / ${m.name}`;
          const sub = document.createElement("div");
          sub.className = "file-meta";
          sub.textContent = `${m.architecture} • ${m.size_mb} MB • ${m.modified} • ${m.has_index ? "Com .index" : "Sem .index"}`;
          left.append(nm, sub);

          const acts = document.createElement("div");
          acts.className = "file-actions";

          const useBtn = document.createElement("button");
          useBtn.className = "btn btn-primary btn-sm";
          useBtn.type = "button";
          useBtn.textContent = "Usar";
          useBtn.addEventListener("click", () => {
            $("convertModelSelect").value = m.pth_path;
            updateSelectedModelIndexHint();
            document.querySelector('[data-tab="convert"]').click();
          });

          const exportBtn = document.createElement("a");
          exportBtn.className = "btn btn-secondary btn-sm";
          exportBtn.href = `/api/models/export?path=${encodeURIComponent(m.pth_path)}`;
          exportBtn.textContent = "Exportar (.zip)";
          exportBtn.download = `${m.project}_voice_model.zip`;

          const dlBtn = document.createElement("a");
          dlBtn.className = "btn btn-ghost btn-sm";
          dlBtn.href = `/api/models/download?path=${encodeURIComponent(m.pth_path)}`;
          dlBtn.textContent = ".pth";
          dlBtn.download = m.name;

          acts.append(useBtn, exportBtn, dlBtn);
          if (m.has_index) {
            const idxBtn = document.createElement("a");
            idxBtn.className = "btn btn-ghost btn-sm";
            idxBtn.href = `/api/models/download?path=${encodeURIComponent(m.index_path)}`;
            idxBtn.textContent = ".index";
            acts.append(idxBtn);
          }

          const delModelBtn = document.createElement("button");
          delModelBtn.className = "btn btn-ghost btn-sm";
          delModelBtn.type = "button";
          delModelBtn.textContent = "Excluir";
          delModelBtn.addEventListener("click", async () => {
            if (!window.confirm(`Deseja excluir o modelo '${m.project} / ${m.name}'?`)) return;
            const r = await fetch(`/api/models?path=${encodeURIComponent(m.pth_path)}`, { method: "DELETE" });
            if (r.ok) {
              showToast(`Modelo '${m.project}' excluído.`, "ok");
              loadModelsAndOutputs();
            } else {
              showToast("Não foi possível excluir o modelo.", "error");
            }
          });
          acts.append(delModelBtn);

          top.append(left, acts);
          item.append(top);
          modelsWrap.appendChild(item);
        });
      }

      // Render Tab 3: Outputs list
      const outWrap = $("outputsList");
      outWrap.innerHTML = "";
      if (!outputs || outputs.length === 0) {
        outWrap.className = "file-list empty-state";
        outWrap.textContent = "Nenhuma conversão realizada ainda.";
      } else {
        outWrap.className = "file-list";
        outputs.forEach((o) => {
          const item = document.createElement("div");
          item.className = "file-item";
          const top = document.createElement("div");
          top.className = "file-item-top";

          const nm = document.createElement("div");
          nm.className = "file-name";
          nm.textContent = o.name;

          const acts = document.createElement("div");
          acts.className = "file-actions";

          const meta = document.createElement("span");
          meta.className = "file-meta";
          meta.textContent = `${formatDuration(o.duration)} • ${o.size_mb} MB`;

          const dl = document.createElement("a");
          dl.className = "btn btn-ghost btn-sm";
          dl.href = o.url;
          dl.download = o.name;
          dl.textContent = "Baixar";

          const del = document.createElement("button");
          del.className = "btn btn-ghost btn-sm";
          del.type = "button";
          del.textContent = "Excluir";
          del.addEventListener("click", async () => {
            await fetch(`/api/outputs/${encodeURIComponent(o.name)}`, { method: "DELETE" });
            loadModelsAndOutputs();
          });

          acts.append(meta, dl, del);
          top.append(nm, acts);

          const audio = document.createElement("audio");
          audio.controls = true;
          audio.preload = "none";
          audio.src = o.url;

          item.append(top, audio);
          outWrap.appendChild(item);
        });
      }
    } catch {
      // ignore
    }
  }

  function updateSelectedModelIndexHint() {
    const sel = $("convertModelSelect");
    const opt = sel.selectedOptions[0];
    if (!opt || !opt.value) return;
    const idx = opt.dataset.indexPath;
    $("convertIndexInfo").textContent = idx
      ? `Índice FAISS associado automaticamente: ${idx.split("/").pop()}`
      : "Este modelo ainda não possui arquivo .index (será convertido sem índice).";
  }

  $("convertModelSelect").addEventListener("change", updateSelectedModelIndexHint);
  $("btnRefreshModels").addEventListener("click", loadModelsAndOutputs);
  $("btnReloadModelsTab").addEventListener("click", loadModelsAndOutputs);

  // Import model (.zip or .pth + .index)
  $("importModelFiles").addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    const info = $("importSelectedInfo");
    $("btnImportModel").disabled = files.length === 0;
    if (files.length === 0) {
      info.classList.add("hidden");
      info.textContent = "";
    } else {
      info.classList.remove("hidden");
      info.textContent = `Selecionado(s): ${files.map((f) => f.name).join(", ")}`;
    }
  });

  $("btnImportModel").addEventListener("click", () => {
    const input = $("importModelFiles");
    const files = Array.from(input.files || []);
    if (files.length === 0) return;

    const form = new FormData();
    files.forEach((f) => form.append("files", f));
    form.append("model_name", $("importModelName").value.trim());

    const btn = $("btnImportModel");
    const wrap = $("importProgressWrap");
    const bar = $("importProgressBar");
    const txt = $("importProgressText");
    btn.disabled = true;
    wrap.classList.remove("hidden");
    bar.style.width = "0%";
    txt.textContent = "Enviando e validando modelo... 0%";

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/models/import");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        bar.style.width = `${pct}%`;
        txt.textContent = pct < 100 ? `Enviando modelo... ${pct}%` : "Extraindo e registrando modelo...";
      }
    };
    xhr.onload = () => {
      wrap.classList.add("hidden");
      input.value = "";
      $("importModelName").value = "";
      $("importSelectedInfo").classList.add("hidden");
      btn.disabled = true;

      if (xhr.status >= 200 && xhr.status < 300) {
        const resp = JSON.parse(xhr.responseText);
        const imp = resp.imported;
        showToast(
          `Modelo '${imp.project}' importado com sucesso${imp.has_index ? " (+ .index)" : ""}!`,
          "ok"
        );
        loadModelsAndOutputs();
      } else {
        let detail = "Falha ao importar modelo.";
        try {
          detail = JSON.parse(xhr.responseText).detail || detail;
        } catch {}
        showToast(detail, "error");
      }
    };
    xhr.onerror = () => {
      wrap.classList.add("hidden");
      btn.disabled = false;
      showToast("Erro de conexão durante a importação.", "error");
    };
    xhr.send(form);
  });

  // Convert input file selection
  $("convertFileInput").addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    convertAudioBlob = file;
    convertAudioName = file.name;
    $("convertInputName").textContent = `Arquivo selecionado: ${file.name}`;
    $("convertInputAudio").src = URL.createObjectURL(file);
    $("convertInputPreview").classList.remove("hidden");
  });

  // Microphone recording
  $("btnRecordMic").addEventListener("click", async () => {
    const btn = $("btnRecordMic");
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      recordChunks = [];
      mediaRecorder = new MediaRecorder(stream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) recordChunks.push(ev.data);
      };
      mediaRecorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        clearInterval(recordInterval);
        btn.classList.remove("recording");
        btn.textContent = "● Gravar Microfone";
        $("recordTimer").textContent = "";
        const blob = new Blob(recordChunks, { type: "audio/webm" });
        convertAudioBlob = blob;
        convertAudioName = "gravacao_microfone.webm";
        $("convertInputName").textContent = `Gravação do microfone (${recordSeconds}s)`;
        $("convertInputAudio").src = URL.createObjectURL(blob);
        $("convertInputPreview").classList.remove("hidden");
        showToast("Gravação pronta para conversão!", "ok");
      };
      mediaRecorder.start();
      recordSeconds = 0;
      btn.classList.add("recording");
      btn.textContent = "■ Parar Gravação";
      $("recordTimer").textContent = "Gravando 0s...";
      recordInterval = setInterval(() => {
        recordSeconds += 1;
        $("recordTimer").textContent = `Gravando ${recordSeconds}s...`;
      }, 1000);
    } catch {
      showToast("Não foi possível acessar o microfone neste navegador.", "error");
    }
  });

  // Run voice conversion
  $("btnConvertNow").addEventListener("click", async () => {
    const sel = $("convertModelSelect");
    const pthPath = sel.value;
    const indexPath = sel.selectedOptions[0]?.dataset.indexPath || "";
    if (!pthPath) {
      showToast("Selecione um modelo treinado primeiro.", "error");
      return;
    }
    if (!convertAudioBlob) {
      showToast("Envie um arquivo de áudio ou grave sua voz pelo microfone.", "error");
      return;
    }

    const btn = $("btnConvertNow");
    btn.disabled = true;
    btn.textContent = "Convertendo na GPU...";

    const form = new FormData();
    form.append("audio", convertAudioBlob, convertAudioName);
    form.append("pth_path", pthPath);
    form.append("index_path", indexPath);
    form.append("pitch", $("convPitch").value);
    form.append("index_rate", $("convIndexRate").value);
    form.append("protect", $("convProtect").value);
    form.append("volume_envelope", $("convVolumeEnv").value);
    form.append("f0_method", $("convF0").value);
    form.append("cleanup_mode", $("convCleanup").value);
    form.append("cleanup_strength", "12");
    form.append("export_format", $("convFormat").value);

    try {
      const res = await fetch("/api/convert", { method: "POST", body: form });
      const data = await res.json();
      if (!res.ok) {
        showToast(data.detail || "Erro na conversão de voz.", "error");
        return;
      }
      $("convertResultEmpty").classList.add("hidden");
      $("convertResultBox").classList.remove("hidden");
      $("convertResultMeta").textContent = `${data.filename} • ${formatDuration(data.duration)} • ${data.size_mb} MB`;
      $("convertOutputAudio").src = `${data.url}?t=${Date.now()}`;
      $("convertDownloadBtn").href = data.url;
      $("convertDownloadBtn").download = data.filename;
      showToast("Voz convertida com sucesso!", "ok");
      loadModelsAndOutputs();
    } catch {
      showToast("Falha na comunicação durante a conversão.", "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "Converter Minha Voz";
    }
  });

  // ------------------------------------------------------------------
  // Boot
  // ------------------------------------------------------------------
  pollSystem();
  loadProjectsDropdown();
  loadProjectFiles(currentProject);
  loadModelsAndOutputs();
  pollJob();

  setInterval(pollJob, 1500);
  setInterval(pollSystem, 4000);
})();
