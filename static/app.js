(() => {
  const sessionId = localStorage.getItem("claim_session_id") || crypto.randomUUID();
  localStorage.setItem("claim_session_id", sessionId);

  const pttBtn = document.getElementById("pttBtn");
  const pttLabel = document.getElementById("pttLabel");
  const resetBtn = document.getElementById("resetBtn");
  const muteBtn = document.getElementById("muteBtn");
  const replayBtn = document.getElementById("replayBtn");
  const langSelect = document.getElementById("langSelect");
  const chatLog = document.getElementById("chatLog");
  const liveBox = document.getElementById("liveTranscriptBox");
  const liveText = document.getElementById("liveTranscriptText");
  const agentAudio = document.getElementById("agentAudio");
  const apiStatusDot = document.getElementById("apiStatusDot");
  const apiWarningBanner = document.getElementById("apiWarningBanner");
  const injuryBanner = document.getElementById("injuryBanner");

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

  function appendMessage(role, text) {
    const div = document.createElement("div");
    div.className = `msg ${role === "user" ? "msg-user" : "msg-agent"}`;
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = role === "user" ? "Caller (Voice)" : "Claim Agent";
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
      verifyBar.innerHTML = `Synthetic policy match: <strong>Verified (${v.match_type})</strong>`;
    } else if (v.mismatch) {
      verifyBar.classList.add("warn");
      verifyBar.innerHTML = `Synthetic policy check: <strong>Policy &amp; vehicle mismatch — please verify by voice</strong>`;
    } else if (v.suggestions && v.suggestions.length) {
      verifyBar.classList.add("warn");
      const sug = v.suggestions.map((s) => `${s.vehicle_number} / ${s.policy_number}`).join("; ");
      verifyBar.innerHTML = `Close synthetic match: <strong>${sug}</strong>`;
    } else {
      verifyBar.innerHTML = `Synthetic policy match: <strong>Waiting for IDs</strong>`;
    }

    if (claim.status === "paused_injury") {
      injuryBanner.classList.remove("hidden");
    } else {
      injuryBanner.classList.add("hidden");
    }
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

      const sRes = await fetch(`/api/session/${sessionId}`);
      const sData = await sRes.json();
      renderClaim(sData.claim);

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
      // Fallback to Gnani Prisma v3.0 REST if streaming WS didn't return final text
      if (!latestTranscript && pcmChunks.length > 2) {
        liveText.textContent = "Transcribing clip via Prisma v3.0 REST...";
        const wavBlob = encodeWavFromPcm16(pcmChunks, 16000);
        const fd = new FormData();
        fd.append("audio_file", wavBlob, "ptt.wav");
        fd.append("language_code", langSelect.value || "indic-auto");
        fd.append("session_id", sessionId);
        const restRes = await fetch("/api/stt/rest", { method: "POST", body: fd });
        if (restRes.ok) {
          const restJson = await restRes.json();
          latestTranscript = (restJson.transcript || "").trim();
          if (restJson.detected_language_code) latestDetectedLang = restJson.detected_language_code;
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
          }),
        });
        const turnData = await turnRes.json();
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
    if (e.code === "Space" && !e.repeat && document.activeElement?.tagName !== "SELECT") {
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
    const data = await res.json();
    renderClaim(data.claim);
    chatLog.innerHTML = "";
    appendMessage(
      "agent",
      "Started a new claim. Hold the mic button and tell me what happened. First, is anyone hurt?"
    );
  });

  loadHealthAndPolicies();
})();
