(() => {
  "use strict";

  const DEFAULT_NEGATIVE_PROMPT =
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走";

  const PROMPT_EXAMPLES = {
    t2v: [
      {
        label: "赛博雨夜街头",
        text: "电影级航拍推进镜头，霓虹灯光映照在刚下过雨的黑色柏油街道上，一辆流线型复古跑车缓缓驶过，水花溅起，蒸汽从井盖缓缓升腾，暖琥珀色车灯与冷蓝色霓虹形成强烈对比，浅景深，35mm 胶片质感。",
      },
      {
        label: "海浪日落慢镜",
        text: "低角度慢动作镜头，金色夕阳洒在澎湃的海面上，一道澄澈的浪花卷起并炸开晶莹水雾，海鸥在逆光中掠过远方海平面，自然光影与真实流体物理效果。",
      },
      {
        label: "雪山木屋晨光",
        text: "宽画幅平移镜头，清晨第一缕阳光照亮覆雪松林中的原木小屋，烟囱升起袅袅白烟，雪花在空气中轻盈飘落，静谧的北欧电影色调。",
      },
    ],
    i2v: [
      {
        label: "缓慢推镜呼吸感",
        text: "镜头缓缓向前推进，画面主体保持高度一致，衣角与发丝随微风轻柔摆动，光线产生细腻的自然流动与景深变化，电影级质感。",
      },
      {
        label: "环绕运镜",
        text: "摄影机围绕主体平稳向右环绕运镜，背景产生自然的视差与柔焦变化，环境中的尘埃微粒在暖色阳光中缓慢漂浮。",
      },
      {
        label: "海边风起动态",
        text: "主体自然眨眼并微微转头看向远方，海风吹拂头发与衣服，背景海浪缓慢翻涌，云层在天空中平稳移动，写实电影摄影风格。",
      },
    ],
  };

  const state = {
    mode: "t2v",
    resolutionPreset: "1280x720",
    numFrames: 81,
    firstImageFile: null,
    firstImageOrigSize: null,
    lastImageFile: null,
    jobs: [],
    selectedJobId: null,
    activeEventSource: null,
  };

  const els = {
    engineDot: document.getElementById("engineDot"),
    engineLabel: document.getElementById("engineLabel"),
    gpuTelemetry: document.getElementById("gpuTelemetry"),
    queueTelemetry: document.getElementById("queueTelemetry"),
    tabT2V: document.getElementById("tabT2V"),
    tabI2V: document.getElementById("tabI2V"),
    i2vUploadSection: document.getElementById("i2vUploadSection"),
    firstDropzone: document.getElementById("firstDropzone"),
    firstImageInput: document.getElementById("firstImageInput"),
    firstDropzoneEmpty: document.getElementById("firstDropzoneEmpty"),
    firstPreviewWrap: document.getElementById("firstPreviewWrap"),
    firstPreviewImg: document.getElementById("firstPreviewImg"),
    firstImageDims: document.getElementById("firstImageDims"),
    clearFirstImageBtn: document.getElementById("clearFirstImageBtn"),
    lastDropzone: document.getElementById("lastDropzone"),
    lastImageInput: document.getElementById("lastImageInput"),
    lastDropzoneEmpty: document.getElementById("lastDropzoneEmpty"),
    lastPreviewWrap: document.getElementById("lastPreviewWrap"),
    lastPreviewImg: document.getElementById("lastPreviewImg"),
    lastImageDims: document.getElementById("lastImageDims"),
    clearLastImageBtn: document.getElementById("clearLastImageBtn"),
    promptInput: document.getElementById("promptInput"),
    promptCount: document.getElementById("promptCount"),
    promptExamples: document.getElementById("promptExamples"),
    autoAspectChip: document.getElementById("autoAspectChip"),
    resolutionPresets: document.getElementById("resolutionPresets"),
    durationPresets: document.getElementById("durationPresets"),
    dimReadout: document.getElementById("dimReadout"),
    negativePromptInput: document.getElementById("negativePromptInput"),
    stepsInput: document.getElementById("stepsInput"),
    fpsInput: document.getElementById("fpsInput"),
    cfgHighInput: document.getElementById("cfgHighInput"),
    cfgLowInput: document.getElementById("cfgLowInput"),
    flowShiftInput: document.getElementById("flowShiftInput"),
    seedInput: document.getElementById("seedInput"),
    formError: document.getElementById("formError"),
    generateForm: document.getElementById("generateForm"),
    submitBtn: document.getElementById("submitBtn"),
    submitBtnLabel: document.getElementById("submitBtnLabel"),
    stageEmpty: document.getElementById("stageEmpty"),
    stageProgress: document.getElementById("stageProgress"),
    progressStageTag: document.getElementById("progressStageTag"),
    progressElapsed: document.getElementById("progressElapsed"),
    progressPercent: document.getElementById("progressPercent"),
    progressStepText: document.getElementById("progressStepText"),
    progressTrack: document.getElementById("progressTrack"),
    progressFill: document.getElementById("progressFill"),
    progressPrompt: document.getElementById("progressPrompt"),
    cancelActiveBtn: document.getElementById("cancelActiveBtn"),
    videoPlayer: document.getElementById("videoPlayer"),
    stageError: document.getElementById("stageError"),
    stageErrorText: document.getElementById("stageErrorText"),
    stageMeta: document.getElementById("stageMeta"),
    metaMode: document.getElementById("metaMode"),
    metaSpecs: document.getElementById("metaSpecs"),
    metaPrompt: document.getElementById("metaPrompt"),
    metaMetrics: document.getElementById("metaMetrics"),
    downloadVideoLink: document.getElementById("downloadVideoLink"),
    deleteJobBtn: document.getElementById("deleteJobBtn"),
    historyRail: document.getElementById("historyRail"),
    historyCount: document.getElementById("historyCount"),
  };

  function computeAutoDims(origW, origH, maxArea = 1280 * 720, mod = 16) {
    const ratio = origH / origW;
    let h = Math.floor(Math.round(Math.sqrt(maxArea * ratio)) / mod) * mod;
    let w = Math.floor(Math.round(Math.sqrt(maxArea / ratio)) / mod) * mod;
    h = Math.max(256, Math.min(1920, h));
    w = Math.max(256, Math.min(1920, w));
    return [Math.floor(w / mod) * mod, Math.floor(h / mod) * mod];
  }

  function resolvedDims() {
    if (state.resolutionPreset === "auto" && state.firstImageOrigSize) {
      return computeAutoDims(state.firstImageOrigSize[0], state.firstImageOrigSize[1]);
    }
    if (state.resolutionPreset === "auto") {
      return [1280, 720];
    }
    const [w, h] = state.resolutionPreset.split("x").map(Number);
    return [w, h];
  }

  function updateDimReadout() {
    const [w, h] = resolvedDims();
    const explicitShift = els.flowShiftInput.value.trim();
    const autoShift = w * h >= Math.floor(1280 * 720 * 0.75) ? 5.0 : 3.0;
    const shiftText = explicitShift ? explicitShift : `${autoShift.toFixed(1)} (自动)`;
    els.dimReadout.textContent = `输出尺寸：${w} × ${h} · Flow Shift: ${shiftText}`;
  }

  function renderExamples() {
    els.promptExamples.innerHTML = "";
    for (const item of PROMPT_EXAMPLES[state.mode]) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-chip";
      btn.textContent = item.label;
      btn.addEventListener("click", () => {
        els.promptInput.value = item.text;
        els.promptCount.textContent = String(item.text.length);
        els.promptInput.focus();
      });
      els.promptExamples.appendChild(btn);
    }
  }

  function setMode(mode) {
    state.mode = mode;
    const isI2V = mode === "i2v";
    els.tabT2V.classList.toggle("is-active", !isI2V);
    els.tabT2V.setAttribute("aria-selected", String(!isI2V));
    els.tabI2V.classList.toggle("is-active", isI2V);
    els.tabI2V.setAttribute("aria-selected", String(isI2V));
    els.i2vUploadSection.classList.toggle("is-hidden", !isI2V);
    els.autoAspectChip.classList.toggle("is-hidden", !isI2V);

    if (isI2V) {
      els.cfgHighInput.value = "3.5";
      els.cfgLowInput.value = "";
      selectResolutionPreset("auto");
    } else {
      els.cfgHighInput.value = "4.0";
      els.cfgLowInput.value = "3.0";
      if (state.resolutionPreset === "auto") {
        selectResolutionPreset("1280x720");
      }
    }
    hideFormError();
    renderExamples();
    updateDimReadout();
  }

  function selectResolutionPreset(preset) {
    state.resolutionPreset = preset;
    for (const btn of els.resolutionPresets.querySelectorAll(".chip")) {
      btn.classList.toggle("is-active", btn.dataset.preset === preset);
    }
    updateDimReadout();
  }

  function showFormError(msg) {
    els.formError.textContent = msg;
    els.formError.classList.remove("is-hidden");
  }

  function hideFormError() {
    els.formError.classList.add("is-hidden");
    els.formError.textContent = "";
  }

  function wireDropzone(dropzone, input, onFileSelected) {
    dropzone.addEventListener("click", (e) => {
      if (e.target.closest(".text-btn")) return;
      input.click();
    });
    dropzone.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) onFileSelected(file);
    });
    input.addEventListener("change", () => {
      const file = input.files?.[0];
      if (file) onFileSelected(file);
    });
  }

  function setPreviewImage(file, emptyEl, wrapEl, imgEl, dimsEl, cb) {
    const url = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      imgEl.src = url;
      emptyEl.classList.add("is-hidden");
      wrapEl.classList.remove("is-hidden");
      const orig = [probe.naturalWidth, probe.naturalHeight];
      const [tw, th] = computeAutoDims(orig[0], orig[1]);
      dimsEl.textContent = `原图 ${orig[0]}×${orig[1]} → 目标 ${tw}×${th}`;
      cb(orig);
    };
    probe.onerror = () => {
      URL.revokeObjectURL(url);
      showFormError("无法读取所选图片文件，请选择有效的 PNG / JPG / WebP 图片。");
    };
    probe.src = url;
  }

  function clearFirstImage() {
    state.firstImageFile = null;
    state.firstImageOrigSize = null;
    els.firstImageInput.value = "";
    els.firstPreviewImg.src = "";
    els.firstPreviewWrap.classList.add("is-hidden");
    els.firstDropzoneEmpty.classList.remove("is-hidden");
    updateDimReadout();
  }

  function clearLastImage() {
    state.lastImageFile = null;
    els.lastImageInput.value = "";
    els.lastPreviewImg.src = "";
    els.lastPreviewWrap.classList.add("is-hidden");
    els.lastDropzoneEmpty.classList.remove("is-hidden");
  }

  function stageLabelText(stage) {
    const map = {
      queued: "QUEUED · 等待队列",
      starting: "INITIALIZING · 启动任务",
      loading_pipeline: "LOADING · 加载模型权重",
      high_noise_moe: "HIGH-NOISE MOE · 高噪声专家去噪",
      low_noise_moe: "LOW-NOISE MOE · 低噪声专家精修",
      denoising: "DENOISING · 视频扩散去噪",
      encoding_mp4: "ENCODING · H.264 视频封装",
      cancelling: "CANCELLING · 正在取消",
    };
    return map[stage] || stage.toUpperCase();
  }

  function renderSelectedJob(job) {
    els.stageEmpty.classList.add("is-hidden");
    els.stageProgress.classList.add("is-hidden");
    els.videoPlayer.classList.add("is-hidden");
    els.stageError.classList.add("is-hidden");
    els.stageMeta.classList.add("is-hidden");

    if (!job) {
      els.stageEmpty.classList.remove("is-hidden");
      return;
    }

    if (job.status === "queued" || job.status === "running") {
      els.stageProgress.classList.remove("is-hidden");
      const pct = Math.round((job.progress?.fraction || 0) * 100);
      els.progressStageTag.textContent = stageLabelText(job.progress?.stage || job.status);
      els.progressElapsed.textContent = `${(job.progress?.elapsed_seconds || 0).toFixed(1)}s`;
      els.progressPercent.textContent = `${pct}%`;
      els.progressStepText.textContent = `${job.progress?.step || 0} / ${job.progress?.total_steps || job.num_inference_steps} 步`;
      els.progressTrack.setAttribute("aria-valuenow", String(pct));
      els.progressFill.style.width = `${pct}%`;
      els.progressPrompt.textContent = job.prompt;
      els.cancelActiveBtn.dataset.jobId = job.job_id;
      return;
    }

    if (job.status === "completed" && job.video_url) {
      const targetSrc = `${job.video_url}`;
      if (els.videoPlayer.dataset.currentJobId !== job.job_id) {
        els.videoPlayer.dataset.currentJobId = job.job_id;
        els.videoPlayer.src = targetSrc;
        els.videoPlayer.poster = job.thumbnail_url || "";
        els.videoPlayer.load();
      }
      els.videoPlayer.classList.remove("is-hidden");
      els.stageMeta.classList.remove("is-hidden");
      els.metaMode.textContent = job.mode === "i2v" ? "I2V-A14B" : "T2V-A14B";
      els.metaSpecs.textContent = `${job.width}×${job.height} · ${job.num_frames} 帧 · ${job.fps} fps · Seed ${job.seed}`;
      els.metaPrompt.textContent = job.prompt;

      const metricParts = [];
      if (job.metrics?.inference_seconds != null) {
        metricParts.push(`耗时 ${job.metrics.inference_seconds.toFixed(2)}s`);
      }
      if (job.metrics?.seconds_per_step != null) {
        metricParts.push(`${job.metrics.seconds_per_step.toFixed(3)} s/step`);
      }
      if (job.metrics?.peak_vram_gb != null) {
        metricParts.push(`峰值显存 ${job.metrics.peak_vram_gb.toFixed(1)} GB`);
      }
      if (job.metrics?.file_size_bytes != null) {
        metricParts.push(`${(job.metrics.file_size_bytes / (1024 * 1024)).toFixed(2)} MB`);
      }
      els.metaMetrics.textContent = metricParts.join("  ·  ");
      els.downloadVideoLink.href = `${job.video_url}?download=true`;
      els.deleteJobBtn.dataset.jobId = job.job_id;
      return;
    }

    els.stageError.classList.remove("is-hidden");
    els.stageErrorText.textContent = job.status === "cancelled" ? "任务已取消。" : job.error || "未知错误";
    els.stageMeta.classList.remove("is-hidden");
    els.metaMode.textContent = job.mode === "i2v" ? "I2V-A14B" : "T2V-A14B";
    els.metaSpecs.textContent = `${job.width}×${job.height} · ${job.status}`;
    els.metaPrompt.textContent = job.prompt;
    els.metaMetrics.textContent = "";
    els.downloadVideoLink.classList.add("is-hidden");
    els.deleteJobBtn.dataset.jobId = job.job_id;
  }

  function renderHistory() {
    els.historyCount.textContent = `${state.jobs.length} 条`;
    els.historyRail.innerHTML = "";
    if (!state.jobs.length) {
      const empty = document.createElement("div");
      empty.className = "history-placeholder";
      empty.textContent = "暂无生成记录";
      els.historyRail.appendChild(empty);
      return;
    }

    for (const job of state.jobs) {
      const card = document.createElement("button");
      card.type = "button";
      card.className = `history-card${job.job_id === state.selectedJobId ? " is-selected" : ""}`;
      card.addEventListener("click", () => {
        state.selectedJobId = job.job_id;
        els.downloadVideoLink.classList.remove("is-hidden");
        renderSelectedJob(job);
        renderHistory();
        if (job.status === "queued" || job.status === "running") {
          subscribeJob(job.job_id);
        }
      });

      const thumb = document.createElement("div");
      thumb.className = "history-thumb";
      if (job.thumbnail_url) {
        const img = document.createElement("img");
        img.src = job.thumbnail_url;
        img.alt = job.prompt.slice(0, 40);
        img.loading = "lazy";
        thumb.appendChild(img);
      } else {
        const label = document.createElement("span");
        label.className = "history-thumb-label";
        label.textContent =
          job.status === "running"
            ? `${Math.round((job.progress?.fraction || 0) * 100)}%`
            : job.status.toUpperCase();
        thumb.appendChild(label);
      }

      const body = document.createElement("div");
      body.className = "history-body";
      const top = document.createElement("div");
      top.className = "history-top";
      const spec = document.createElement("span");
      spec.textContent = `${job.mode.toUpperCase()} · ${job.width}×${job.height}`;
      const status = document.createElement("span");
      status.className = `pill-status ${job.status}`;
      status.textContent = job.status;
      top.append(spec, status);

      const promptEl = document.createElement("div");
      promptEl.className = "history-prompt";
      promptEl.textContent = job.prompt;

      body.append(top, promptEl);
      card.append(thumb, body);
      els.historyRail.appendChild(card);
    }
  }

  function upsertJob(job) {
    const idx = state.jobs.findIndex((j) => j.job_id === job.job_id);
    if (idx === -1) {
      state.jobs.unshift(job);
    } else {
      state.jobs[idx] = job;
    }
    if (state.selectedJobId === job.job_id) {
      els.downloadVideoLink.classList.remove("is-hidden");
      renderSelectedJob(job);
    }
    renderHistory();
  }

  function closeEventSource() {
    if (state.activeEventSource) {
      state.activeEventSource.close();
      state.activeEventSource = null;
    }
  }

  function subscribeJob(jobId) {
    closeEventSource();
    const es = new EventSource(`/api/v1/jobs/${jobId}/events`);
    state.activeEventSource = es;
    es.onmessage = (evt) => {
      try {
        const job = JSON.parse(evt.data);
        upsertJob(job);
        if (["completed", "failed", "cancelled"].includes(job.status)) {
          closeEventSource();
          refreshHealth();
        }
      } catch (_err) {
        // ignore malformed frame
      }
    };
    es.onerror = () => {
      closeEventSource();
    };
  }

  async function refreshHealth() {
    try {
      const resp = await fetch("/api/v1/health");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const h = await resp.json();
      els.engineDot.className = "status-dot";
      if (h.engine_backend === "wan22" && h.gpu?.available) {
        els.engineDot.classList.add("is-gpu");
        els.engineLabel.textContent = `Wan2.2-A14B · ${h.gpu.device_name || "CUDA"}`;
        els.gpuTelemetry.textContent = `VRAM ${h.gpu.free_vram_gb ?? "—"}/${h.gpu.total_vram_gb ?? "—"} GB · ${h.memory_mode}`;
      } else {
        els.engineDot.classList.add("is-mock");
        els.engineLabel.textContent = "CPU Mock 预览模式";
        els.gpuTelemetry.textContent = `RAM ${h.host_ram_available_gb}/${h.host_ram_total_gb} GB`;
      }
      const q = h.queue_depth + (h.running_job_id ? 1 : 0);
      els.queueTelemetry.textContent = `队列 ${q}`;
    } catch (_err) {
      els.engineDot.className = "status-dot is-error";
      els.engineLabel.textContent = "服务离线";
    }
  }

  async function refreshJobs() {
    try {
      const resp = await fetch("/api/v1/jobs?limit=30");
      if (!resp.ok) return;
      const data = await resp.json();
      state.jobs = data.jobs || [];
      if (!state.selectedJobId && state.jobs.length) {
        state.selectedJobId = state.jobs[0].job_id;
        renderSelectedJob(state.jobs[0]);
        if (["queued", "running"].includes(state.jobs[0].status)) {
          subscribeJob(state.jobs[0].job_id);
        }
      }
      renderHistory();
    } catch (_err) {
      // silent retry on next poll
    }
  }

  async function handleSubmit(e) {
    e.preventDefault();
    hideFormError();
    const prompt = els.promptInput.value.trim();
    if (!prompt) {
      showFormError("请先填写画面描述词 (Prompt)。");
      return;
    }

    const neg = els.negativePromptInput.value.trim() || null;
    const steps = Number(els.stepsInput.value) || 40;
    const fps = Number(els.fpsInput.value) || 16;
    const cfgHigh = Number(els.cfgHighInput.value) || (state.mode === "i2v" ? 3.5 : 4.0);
    const cfgLowRaw = els.cfgLowInput.value.trim();
    const cfgLow = cfgLowRaw ? Number(cfgLowRaw) : null;
    const flowShiftRaw = els.flowShiftInput.value.trim();
    const flowShift = flowShiftRaw ? Number(flowShiftRaw) : null;
    const seedRaw = els.seedInput.value.trim();
    const seed = seedRaw !== "" ? Number(seedRaw) : null;

    els.submitBtn.disabled = true;
    els.submitBtnLabel.textContent = "正在提交...";

    try {
      let resp;
      if (state.mode === "t2v") {
        const [width, height] = resolvedDims();
        resp = await fetch("/api/v1/videos/text-to-video", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            prompt,
            negative_prompt: neg,
            width,
            height,
            num_frames: state.numFrames,
            num_inference_steps: steps,
            guidance_scale: cfgHigh,
            guidance_scale_2: cfgLow,
            flow_shift: flowShift,
            fps,
            seed,
          }),
        });
      } else {
        if (!state.firstImageFile) {
          showFormError("图生视频模式请先上传首帧参考图。");
          return;
        }
        const fd = new FormData();
        fd.append("prompt", prompt);
        fd.append("image", state.firstImageFile);
        if (state.lastImageFile) fd.append("last_image", state.lastImageFile);
        if (neg) fd.append("negative_prompt", neg);
        if (state.resolutionPreset !== "auto") {
          const [w, h] = resolvedDims();
          fd.append("width", String(w));
          fd.append("height", String(h));
        }
        fd.append("num_frames", String(state.numFrames));
        fd.append("num_inference_steps", String(steps));
        fd.append("guidance_scale", String(cfgHigh));
        if (cfgLow != null) fd.append("guidance_scale_2", String(cfgLow));
        if (flowShift != null) fd.append("flow_shift", String(flowShift));
        fd.append("fps", String(fps));
        if (seed != null) fd.append("seed", String(seed));

        resp = await fetch("/api/v1/videos/image-to-video", {
          method: "POST",
          body: fd,
        });
      }

      const data = await resp.json();
      if (!resp.ok) {
        const detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
        showFormError(`提交失败: ${detail}`);
        return;
      }

      els.videoPlayer.dataset.currentJobId = "";
      state.selectedJobId = data.job_id;
      upsertJob(data);
      subscribeJob(data.job_id);
      refreshHealth();
    } catch (err) {
      showFormError(`网络请求失败: ${err.message}`);
    } finally {
      els.submitBtn.disabled = false;
      els.submitBtnLabel.textContent = "生成视频";
    }
  }

  // Event wiring
  els.tabT2V.addEventListener("click", () => setMode("t2v"));
  els.tabI2V.addEventListener("click", () => setMode("i2v"));
  els.promptInput.addEventListener("input", () => {
    els.promptCount.textContent = String(els.promptInput.value.length);
  });
  els.promptInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      els.generateForm.requestSubmit();
    }
  });
  els.flowShiftInput.addEventListener("input", updateDimReadout);

  for (const btn of els.resolutionPresets.querySelectorAll(".chip")) {
    btn.addEventListener("click", () => selectResolutionPreset(btn.dataset.preset));
  }
  for (const btn of els.durationPresets.querySelectorAll(".chip")) {
    btn.addEventListener("click", () => {
      state.numFrames = Number(btn.dataset.frames);
      for (const b of els.durationPresets.querySelectorAll(".chip")) {
        b.classList.toggle("is-active", b === btn);
      }
    });
  }

  wireDropzone(els.firstDropzone, els.firstImageInput, (file) => {
    state.firstImageFile = file;
    setPreviewImage(
      file,
      els.firstDropzoneEmpty,
      els.firstPreviewWrap,
      els.firstPreviewImg,
      els.firstImageDims,
      (orig) => {
        state.firstImageOrigSize = orig;
        updateDimReadout();
      }
    );
  });
  els.clearFirstImageBtn.addEventListener("click", clearFirstImage);

  wireDropzone(els.lastDropzone, els.lastImageInput, (file) => {
    state.lastImageFile = file;
    setPreviewImage(
      file,
      els.lastDropzoneEmpty,
      els.lastPreviewWrap,
      els.lastPreviewImg,
      els.lastImageDims,
      () => {}
    );
  });
  els.clearLastImageBtn.addEventListener("click", clearLastImage);

  els.generateForm.addEventListener("submit", handleSubmit);

  els.cancelActiveBtn.addEventListener("click", async () => {
    const jobId = els.cancelActiveBtn.dataset.jobId;
    if (!jobId) return;
    await fetch(`/api/v1/jobs/${jobId}`, { method: "DELETE" });
    refreshJobs();
  });

  els.deleteJobBtn.addEventListener("click", async () => {
    const jobId = els.deleteJobBtn.dataset.jobId;
    if (!jobId) return;
    await fetch(`/api/v1/jobs/${jobId}`, { method: "DELETE" });
    state.jobs = state.jobs.filter((j) => j.job_id !== jobId);
    if (state.selectedJobId === jobId) {
      els.videoPlayer.dataset.currentJobId = "";
      els.videoPlayer.pause();
      els.videoPlayer.removeAttribute("src");
      state.selectedJobId = state.jobs[0]?.job_id || null;
      renderSelectedJob(state.jobs[0] || null);
    }
    renderHistory();
    refreshHealth();
  });

  // Init
  els.negativePromptInput.value = DEFAULT_NEGATIVE_PROMPT;
  renderExamples();
  updateDimReadout();
  refreshHealth();
  refreshJobs();
  setInterval(refreshHealth, 10000);
})();
