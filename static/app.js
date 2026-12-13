(() => {
  const sessionId = localStorage.getItem("claim_session_id") || crypto.randomUUID();
  localStorage.setItem("claim_session_id", sessionId);

  const pttBtn = document.getElementById("pttBtn");
  const pttLabel = document.getElementById("pttLabel");
  const resetBtn = document.getElementById("resetBtn");
  const themeBtn = document.getElementById("themeBtn");
  const muteBtn = document.getElementById("muteBtn");
  const replayBtn = document.getElementById("replayBtn");
  const langSelect = document.getElementById("langSelect");
  const stateSelect = document.getElementById("stateSelect");
  const callLocalAmbBtn = document.getElementById("callLocalAmbBtn");
  const callHighwayBtn = document.getElementById("callHighwayBtn");
  const injuryBannerText = document.getElementById("injuryBannerText");
  const chatLog = document.getElementById("chatLog");
  const liveBox = document.getElementById("liveTranscriptBox");
  const liveText = document.getElementById("liveTranscriptText");
  const agentAudio = document.getElementById("agentAudio");
  const apiStatusDot = document.getElementById("apiStatusDot");
  const apiWarningBanner = document.getElementById("apiWarningBanner");
  const injuryBanner = document.getElementById("injuryBanner");
  const authOverlay = document.getElementById("authOverlay");
  const authUserBtn = document.getElementById("authUserBtn");
  const phoneInput = document.getElementById("phoneInput");
  const otpInput = document.getElementById("otpInput");
  const demoPhoneBtn = document.getElementById("demoPhoneBtn");
  const sendOtpBtn = document.getElementById("sendOtpBtn");
  const verifyOtpBtn = document.getElementById("verifyOtpBtn");
  const otpStepBox = document.getElementById("otpStepBox");
  const demoOtpBanner = document.getElementById("demoOtpBanner");
  const authErrorMsg = document.getElementById("authErrorMsg");

  let isAuthenticated = false;
  let muted = false;
  let lastAudioUrl = null;
  let isHolding = false;
  let isBusy = false;

  // Audio & WS state
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let sttWs = null;
  let pcmChunks = [];
  let latestTranscript = "";
  let latestDetectedLang = "en-IN";
  let commitResolver = null;

  function applyTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("claim_theme", next);
    themeBtn.textContent = next === "light" ? "🌙" : "☀️";
  }
  applyTheme(localStorage.getItem("claim_theme") || "dark");

  function appendMessage(role, text) {
    const div = document.createElement("div");
    div.className = `msg ${role === "user" ? "msg-user" : "msg-agent"}`;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = role === "user" ? "You" : "Agent";
    const body = document.createElement("div");
    body.className = "msg-body";
    body.textContent = text;
    div.appendChild(meta);
    div.appendChild(body);
    chatLog.appendChild(div);
    chatLog.scrollTop = chatLog.scrollHeight;
  }

  function renderClaim(claim) {
    if (!claim) return;
    document.getElementById("claimIdLabel").textContent = claim.claim_id || "CLM-2026";
    const pill = document.getElementById("claimStatusPill");
    pill.textContent = claim.status.replace("_", " ").toUpperCase();
    pill.className = `status-pill ${claim.status}`;

    document.getElementById("langPill").textContent = claim.detected_language || "indic-auto";
    document.getElementById("fPolicy").textContent = claim.policy_number || "—";
    document.getElementById("fVehicle").textContent = claim.vehicle_number || "—";
    document.getElementById("fDateTime").textContent = claim.date_and_time || "—";
    document.getElementById("fLocation").textContent = claim.location || "—";
    document.getElementById("fParts").textContent =
      claim.damaged_parts && claim.damaged_parts.length ? claim.damaged_parts.join(", ") : "—";
    document.getElementById("fThirdParty").textContent =
      claim.third_party_involved === null
        ? "—"
        : claim.third_party_involved
        ? `Yes${claim.third_party_details ? " (" + claim.third_party_details + ")" : ""}`
        : "No";
    document.getElementById("fHurt").textContent =
      claim.anyone_hurt === null ? "—" : claim.anyone_hurt ? "YES (112 Paused)" : "No";

    const verifyBar = document.getElementById("verifyBar");
    const v = claim.policy_verification || {};
    verifyBar.className = "verify-bar";
    if (v.verified) {
      verifyBar.classList.add("ok");
      verifyBar.innerHTML = `Policy check: <strong>Verified (${v.match_type})</strong>`;
    } else if (v.mismatch) {
      verifyBar.classList.add("warn");
      verifyBar.innerHTML = `Policy check: <strong>Mismatch — please verify by voice</strong>`;
    } else if (v.suggestions && v.suggestions.length) {
      verifyBar.classList.add("warn");
      const sug = v.suggestions.map((s) => `${s.vehicle_number} / ${s.policy_number}`).join("; ");
      verifyBar.innerHTML = `Close match: <strong>${sug}</strong>`;
    } else {
      verifyBar.innerHTML = `Policy check: <strong>Pending</strong>`;
    }

    if (claim.status === "paused_injury") {
      const em = claim.emergency_info || {};
      const amb = em.ambulance_number || "108";
      const stateName = em.state_name || "your state";
      callLocalAmbBtn.href = `tel:${amb}`;
      callLocalAmbBtn.textContent = `Call ${amb} (${stateName})`;
      if (em.on_highway) {
        callHighwayBtn.classList.remove("hidden");
      } else {
        callHighwayBtn.classList.add("hidden");
      }
      injuryBannerText.innerHTML =
        `For <strong>${stateName}</strong>, please call local ambulance <strong>${amb}</strong> or national emergency <strong>112</strong> first` +
        (em.on_highway ? ` (Highway: <strong>1033</strong>)` : "") +
        `. Say <em>"Everyone is safe, resume claim"</em> once safe.`;
      injuryBanner.classList.remove("hidden");
    } else {
      injuryBanner.classList.add("hidden");
    }

    refreshGraphInspector(claim.adaptation_report);
  }

  async function refreshGraphInspector(adaptReport) {
    const box = document.getElementById("graphSummary");
    if (!box || !isAuthenticated) return;
    try {
      const res = await fetch(`/api/graph/${sessionId}`);
      if (!res.ok) return;
      const data = await res.json();
      const g = data.graph || {};
      const r = adaptReport || {};
      const safety = r.safety || {};
      const idTrust = r.id_trust || {};
      const gp = r.graph_prune || g.last_prune || {};
      box.innerHTML =
        `<div class="synthetic-row"><span>Graph</span><span class="mono">${g.node_count || 0} nodes · ${g.edge_count || 0} edges</span></div>` +
        `<div class="synthetic-row"><span>Pruned</span><span class="mono">${gp.pruned_stale_nodes || 0} stale nodes · clean=${gp.verified_clean ?? true}</span></div>` +
        `<div class="synthetic-row"><span>Safety</span><span class="mono">${safety.tier || "SAFE"} (${safety.score ?? 0})</span></div>` +
        `<div class="synthetic-row"><span>ID Trust</span><span class="mono">${idTrust.tier || "READBACK_REQUIRED"}</span></div>`;
    } catch (_) {}
  }

  function showAuthModal(msg = "") {
    isAuthenticated = false;
    authUserBtn.classList.add("hidden");
    authOverlay.classList.remove("hidden");
    if (msg) {
      authErrorMsg.textContent = msg;
      authErrorMsg.classList.remove("hidden");
    } else {
      authErrorMsg.classList.add("hidden");
    }
  }

  function setAuthenticatedUI(phoneMasked) {
    isAuthenticated = true;
    authOverlay.classList.add("hidden");
    authErrorMsg.classList.add("hidden");
    authUserBtn.textContent = `🔓 ${phoneMasked || "Verified"} · Logout`;
    authUserBtn.classList.remove("hidden");
  }

  async function checkAuthAndLoadSession() {
    const authRes = await fetch("/api/auth/me");
    const authData = await authRes.json();
    if (!authData.authenticated) {
      showAuthModal();
      return;
    }
    setAuthenticatedUI(authData.phone_masked);
    const sRes = await fetch(`/api/session/${sessionId}`);
    if (sRes.status === 401) {
      showAuthModal("Session expired. Please verify OTP again.");
      return;
    }
    const sData = await sRes.json();
    renderClaim(sData.claim);
  }

  async function loadHealthAndPolicies() {
    try {
      const hRes = await fetch("/api/health");
      const health = await hRes.json();
      if (health.gnani_api_configured) {
        apiStatusDot.classList.add("ok");
        apiWarningBanner.classList.add("hidden");
      } else {
        apiStatusDot.classList.remove("ok");
        apiWarningBanner.classList.remove("hidden");
      }

      await checkAuthAndLoadSession();

      const pRes = await fetch("/api/policies");
      const pData = await pRes.json();
      const listEl = document.getElementById("syntheticList");
      listEl.innerHTML = "";
      (pData.policies || []).forEach((p) => {
        const row = document.createElement("div");
        row.className = "synthetic-row";
        row.innerHTML = `<span><strong>${p.policy_number}</strong></span><span class="mono">${p.vehicle_number}</span>`;
        listEl.appendChild(row);
      });

      const eRes = await fetch("/api/emergency-numbers");
      const eData = await eRes.json();
      (eData.states || []).forEach((st) => {
        const opt = document.createElement("option");
        opt.value = st.state_code;
        opt.textContent = `${st.state_name} (${st.ambulance_number})`;
        stateSelect.appendChild(opt);
      });
    } catch (err) {
      console.error("Startup load error:", err);
    }
  }

  function floatTo16BitPCM(float32Array) {
    const buffer = new ArrayBuffer(float32Array.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < float32Array.length; i++) {
      let s = Math.max(-1, Math.min(1, float32Array[i]));
      view.setInt16(i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Uint8Array(buffer);
  }

  function downsampleBuffer(buffer, inputRate, outputRate) {
    if (outputRate === inputRate) return buffer;
    const ratio = inputRate / outputRate;
    const newLen = Math.round(buffer.length / ratio);
    const result = new Float32Array(newLen);
    let offsetResult = 0;
    let offsetBuffer = 0;
    while (offsetResult < result.length) {
      const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
      let accum = 0;
      let count = 0;
      for (let i = offsetBuffer; i < nextOffsetBuffer && i < buffer.length; i++) {
        accum += buffer[i];
        count++;
      }
      result[offsetResult] = count ? accum / count : 0;
      offsetResult++;
      offsetBuffer = nextOffsetBuffer;
    }
    return result;
  }

  function encodeWavFromPcm16(chunks, sampleRate = 16000) {
    const totalBytes = chunks.reduce((sum, c) => sum + c.byteLength, 0);
    const wav = new ArrayBuffer(44 + totalBytes);
    const view = new DataView(wav);
    const writeStr = (off, str) => {
      for (let i = 0; i < str.length; i++) view.setUint8(off + i, str.charCodeAt(i));
    };
    writeStr(0, "RIFF");
    view.setUint32(4, 36 + totalBytes, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeStr(36, "data");
    view.setUint32(40, totalBytes, true);
    let offset = 44;
    for (const c of chunks) {
      new Uint8Array(wav, offset, c.byteLength).set(c);
      offset += c.byteLength;
    }
    return new Blob([wav], { type: "audio/wav" });
  }

  async function playAgentVoice(text, language) {
    if (muted || !text) return;
    try {
      const res = await fetch("/api/tts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, language: language || "en-IN" }),
      });
      if (!res.ok) return;
      const blob = await res.blob();
      if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
      lastAudioUrl = URL.createObjectURL(blob);
      agentAudio.src = lastAudioUrl;
      replayBtn.disabled = false;
      await agentAudio.play().catch(() => {});
    } catch (err) {
      console.warn("TTS playback skipped:", err);
    }
  }

  async function startPushToTalk() {
    if (!isAuthenticated) {
      showAuthModal("Verify OTP first to use voice claim intake.");
      return;
    }
    if (isHolding || isBusy) return;
    isHolding = true;
    latestTranscript = "";
    pcmChunks = [];
    pttBtn.classList.add("recording");
    pttLabel.textContent = "LISTENING... RELEASE TO SEND";
    liveBox.classList.remove("hidden");
    liveText.textContent = "Connecting to Gnani Prisma v3.0...";

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });

      audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const inputRate = audioCtx.sampleRate;
      sourceNode = audioCtx.createMediaStreamSource(mediaStream);
      processorNode = audioCtx.createScriptProcessor(4096, 1, 1);

      const proto = location.protocol === "https:" ? "wss" : "ws";
      const langParam = encodeURIComponent(langSelect.value || "indic-auto");
      sttWs = new WebSocket(`${proto}://${location.host}/ws/stt/${sessionId}?sample_rate=16000&language_code=${langParam}`);
      sttWs.binaryType = "arraybuffer";

      sttWs.onopen = () => {
        liveText.textContent = "Speak now...";
      };

      sttWs.onmessage = (evt) => {
        try {
          const msg = JSON.parse(evt.data);
          if (msg.type === "transcript" && msg.text) {
            if (msg.is_final) {
              latestTranscript = (latestTranscript ? latestTranscript + " " : "") + msg.text.trim();
              liveText.textContent = latestTranscript;
            } else {
              liveText.textContent = (latestTranscript ? latestTranscript + " " : "") + msg.text;
            }
            const lang = msg.detected_language_code || msg.language_code;
            if (lang) {
              latestDetectedLang = lang;
            }
            if (msg.is_final && commitResolver) {
              commitResolver();
              commitResolver = null;
            }
          } else if (msg.type === "error") {
            liveText.textContent = msg.message || "STT error";
          }
        } catch (_) {}
      };

      processorNode.onaudioprocess = (e) => {
        if (!isHolding) return;
        const raw = e.inputBuffer.getChannelData(0);
        const down = downsampleBuffer(raw, inputRate, 16000);
        const pcm16 = floatTo16BitPCM(down);
        pcmChunks.push(pcm16);
        if (sttWs && sttWs.readyState === WebSocket.OPEN) {
          // Send ~1024-2048 byte frames smoothly
          sttWs.send(pcm16.buffer);
        }
      };

      sourceNode.connect(processorNode);
      processorNode.connect(audioCtx.destination);
    } catch (err) {
      isHolding = false;
      pttBtn.classList.remove("recording");
      pttLabel.textContent = "HOLD TO TALK";
      liveBox.classList.add("hidden");
      appendMessage("agent", `Microphone error: ${err.message}`);
    }
  }

  async function stopPushToTalk() {
    if (!isHolding) return;
    isHolding = false;
    isBusy = true;
    pttBtn.classList.remove("recording");
    pttBtn.classList.add("busy");
    pttLabel.textContent = "PROCESSING...";

    try {
      if (sttWs && sttWs.readyState === WebSocket.OPEN) {
        sttWs.send(JSON.stringify({ type: "commit" }));
        await new Promise((resolve) => {
          commitResolver = resolve;
          setTimeout(resolve, 1400);
        });
      }
    } catch (_) {}

    // Teardown audio capture
    try {
      if (processorNode) processorNode.disconnect();
      if (sourceNode) sourceNode.disconnect();
      if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
      if (audioCtx) await audioCtx.close();
      if (sttWs && sttWs.readyState === WebSocket.OPEN) sttWs.close();
    } catch (_) {}

    try {
      let latestSnrDb = null;
      // Fallback to Gnani Prisma v3.0 REST if streaming WS didn't return final text
      if (!latestTranscript && pcmChunks.length > 2) {
        liveText.textContent = "Transcribing clip via Prisma v3.0 REST...";
        const wavBlob = encodeWavFromPcm16(pcmChunks, 16000);
        const fd = new FormData();
        fd.append("audio_file", wavBlob, "ptt.wav");
        fd.append("language_code", langSelect.value || "indic-auto");
        fd.append("session_id", sessionId);
        const restRes = await fetch("/api/stt/rest", { method: "POST", body: fd });
        if (restRes.status === 401) {
          showAuthModal("Session expired. Please verify OTP again.");
          return;
        }
        if (restRes.ok) {
          const restJson = await restRes.json();
          latestTranscript = (restJson.transcript || "").trim();
          if (restJson.detected_language_code) latestDetectedLang = restJson.detected_language_code;
          if (restJson.audio_adaptation && typeof restJson.audio_adaptation.snr_db === "number") {
            latestSnrDb = restJson.audio_adaptation.snr_db;
          }
        } else {
          const errJson = await restRes.json().catch(() => ({}));
          appendMessage("agent", errJson.detail || "Gnani STT failed. Check GNANI_API_KEY in .env.");
        }
      }

      if (latestTranscript) {
        appendMessage("user", latestTranscript);
        const turnRes = await fetch("/api/turn", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: sessionId,
            transcript: latestTranscript,
            language_code: latestDetectedLang,
            state_code: stateSelect.value || "AUTO",
            snr_db: latestSnrDb,
          }),
        });
        const turnData = await turnRes.json();
        if (turnRes.status === 401) {
          showAuthModal("Session expired. Please verify OTP again.");
          return;
        }
        if (!turnRes.ok) {
          appendMessage("agent", turnData.detail || "Gnani Evon v3.5 error.");
        } else {
          renderClaim(turnData.claim);
          appendMessage("agent", turnData.reply_text);
          await playAgentVoice(turnData.reply_text, turnData.claim?.detected_language);
        }
      }
    } finally {
      liveBox.classList.add("hidden");
      pttBtn.classList.remove("busy");
      pttLabel.textContent = "HOLD TO TALK";
      isBusy = false;
    }
  }

  pttBtn.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    startPushToTalk();
  });
  window.addEventListener("pointerup", () => stopPushToTalk());
  window.addEventListener("pointercancel", () => stopPushToTalk());

  // Optional Spacebar push-to-talk for laptop judging
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (e.code === "Space" && !e.repeat && isAuthenticated && tag !== "SELECT" && tag !== "INPUT") {
      e.preventDefault();
      startPushToTalk();
    }
  });
  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && isHolding) {
      e.preventDefault();
      stopPushToTalk();
    }
  });

  themeBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  muteBtn.addEventListener("click", () => {
    muted = !muted;
    muteBtn.textContent = muted ? "🔇" : "🔊";
    if (muted) agentAudio.pause();
  });

  replayBtn.addEventListener("click", () => {
    if (lastAudioUrl) agentAudio.play().catch(() => {});
  });

  resetBtn.addEventListener("click", async () => {
    const res = await fetch("/api/session/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    if (res.status === 401) {
      showAuthModal("Session expired. Please verify OTP again.");
      return;
    }
    const data = await res.json();
    renderClaim(data.claim);
    chatLog.innerHTML = "";
    appendMessage(
      "agent",
      "New claim ready. Hold the mic and tell me what happened. First, is anyone hurt?"
    );
  });

  demoPhoneBtn.addEventListener("click", () => {
    phoneInput.value = "9000000001";
    authErrorMsg.classList.add("hidden");
  });

  sendOtpBtn.addEventListener("click", async () => {
    authErrorMsg.classList.add("hidden");
    sendOtpBtn.disabled = true;
    try {
      const res = await fetch("/api/auth/request-otp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ phone: phoneInput.value || "9000000001" }),
      });
      const data = await res.json();
      if (!res.ok) {
        authErrorMsg.textContent = data.detail || "Failed to send OTP.";
        authErrorMsg.classList.remove("hidden");
        return;
      }
      otpStepBox.classList.remove("hidden");
      if (data.demo_otp) {
        demoOtpBanner.textContent = `Demo OTP for ${data.phone_masked}: ${data.demo_otp}`;
        demoOtpBanner.classList.remove("hidden");
        otpInput.value = data.demo_otp;
      } else {
        demoOtpBanner.classList.add("hidden");
      }
      otpInput.focus();
    } finally {
      sendOtpBtn.disabled = false;
    }
  });

  verifyOtpBtn.addEventListener("click", async () => {
    authErrorMsg.classList.add("hidden");
    verifyOtpBtn.disabled = true;
    try {
      const res = await fetch("/api/auth/verify-otp", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          phone: phoneInput.value || "9000000001",
          otp: otpInput.value,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        authErrorMsg.textContent = data.detail || "Invalid OTP.";
        authErrorMsg.classList.remove("hidden");
        return;
      }
      setAuthenticatedUI(data.phone_masked);
      await checkAuthAndLoadSession();
    } finally {
      verifyOtpBtn.disabled = false;
    }
  });

  authUserBtn.addEventListener("click", async () => {
    await fetch("/api/auth/logout", { method: "POST" });
    otpStepBox.classList.add("hidden");
    demoOtpBanner.classList.add("hidden");
    otpInput.value = "";
    showAuthModal();
  });

  loadHealthAndPolicies();
})();
