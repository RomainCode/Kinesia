document.addEventListener('DOMContentLoaded', () => {

    // --- Éléments DOM principaux ---
    const video = document.getElementById('videoElement');
    const cameraPlaceholder = document.getElementById('cameraPlaceholder');
    const cameraLoadingDots = document.getElementById('cameraLoadingDots');
    const cameraLabel = document.getElementById('cameraLabel');
    const switchCameraBtn = document.getElementById('switchCameraBtn');
    const stageLoadingOverlay = document.getElementById('stageLoadingOverlay');
    const stageLoadingText = document.getElementById('stageLoadingText');
    const signStatusText = document.getElementById('signStatusText');
    const signStatusDot = document.getElementById('signStatusDot');
    const signStatusDots = document.getElementById('signStatusDots');
    const activeModelShortcut = document.getElementById('activeModelShortcut');

    const openSettingsBtn = document.getElementById('openSettingsBtn');
    const settingsModal = document.getElementById('settingsModal');
    const closeSettingsBtn = document.getElementById('closeSettingsBtn');
    const modelOptionsList = document.getElementById('modelOptionsList');
    const settingsStatusText = document.getElementById('settingsStatusText');
    const settingsLoadingDots = document.getElementById('settingsLoadingDots');
    const settingsNavItems = document.querySelectorAll('.settings-nav-item');
    const settingsTabModel = document.getElementById('settingsTabModel');
    const settingsTabOther = document.getElementById('settingsTabOther');
    const settingsSpeechToggle = document.getElementById('settingsSpeechToggle');
    const settingsMotionDetectToggle = document.getElementById('settingsMotionDetectToggle');
    const settingsResetBufferBtn = document.getElementById('settingsResetBufferBtn');
    const settingsClearChatBtn = document.getElementById('settingsClearChatBtn');

    const chatInput = document.getElementById('chatInput');
    const audioBtn = document.getElementById('audioBtn');
    const submitBtn = document.getElementById('submitBtn');
    const chatMessages = document.getElementById('chatMessages');
    const chatEmptyState = document.getElementById('chatEmptyState');
    const chatLoadingDots = document.getElementById('chatLoadingDots');
    const chatEmptyText = document.getElementById('chatEmptyText');
    const clearChatBtn = document.getElementById('clearChatBtn');

    // --- État applicatif ---
    let currentStream = null;
    let currentFacingMode = 'user';
    let isMediaPipeReady = false;
    let isProcessingFrame = false;

    let CLIENT_UUID = localStorage.getItem('lsf_client_uuid') || '';
    let SELECTED_MODEL = localStorage.getItem('kinesia_selected_model') || '';
    let AVAILABLE_MODELS = [];
    let isSwitchingModel = false;

    const TARGET_FPS = 15.0;
    const FRAME_INTERVAL_MS = 1000.0 / TARGET_FPS;
    const BATCH_SEND_SIZE = 5;
    const PRE_ROLL_MAX_FRAMES = 6;
    const MOTION_SPEED_THRESH = 0.16;
    const FAST_MOTION_THRESH = 0.45;
    const MIN_MOTION_STREAK = 3;
    const IDLE_FLUSH_FRAMES = 7;

    let lastCaptureTs = 0;
    let pendingFrames = [];
    let preRollFrames = [];
    let isSendingBatch = false;
    let inactiveFramesCount = 0;
    let activeMotionStreak = 0;
    let isStreamingActive = false;
    const savedMotionDetectPref = localStorage.getItem('kinesia_client_motion_detect');
    let isClientMotionDetectionEnabled = savedMotionDetectPref === null ? true : savedMotionDetectPref !== 'false';
    if (settingsMotionDetectToggle) {
        settingsMotionDetectToggle.checked = isClientMotionDetectionEnabled;
    }

    let prevRightHand = null;
    let prevLeftHand = null;

    // --- Indicateur d'état caméra / reconnaissance ---
    function setSignStatus(text, state = 'loading') {
        if (signStatusText) {
            signStatusText.textContent = text;
        }
        if (signStatusDot) {
            signStatusDot.className = `status-dot ${state}`;
        }
        if (signStatusDots) {
            signStatusDots.classList.toggle('hidden', state !== 'loading');
        }
    }

    function setStageLoading(isVisible, text = '') {
        if (stageLoadingText && text) {
            stageLoadingText.textContent = text;
        }
        if (stageLoadingOverlay) {
            stageLoadingOverlay.classList.toggle('hidden', !isVisible);
        }
    }

    function setChatStartupReady(cameraAvailable = true) {
        if (chatLoadingDots) {
            chatLoadingDots.classList.add('hidden');
        }
        if (chatEmptyText) {
            chatEmptyText.textContent = cameraAvailable
                ? "Signez devant la caméra pour transcrire en texte, ou écrivez un message ci-dessous pour animer l'avatar."
                : "Caméra indisponible : vous pouvez tout de même écrire un message ci-dessous pour animer l'avatar.";
        }
    }

    function updateActiveModelShortcut(label) {
        if (activeModelShortcut && label) {
            activeModelShortcut.textContent = label;
        }
    }

    // --- Modale Paramètres (2 colonnes : Modèle IA / Autre) ---
    settingsNavItems.forEach((btn) => {
        btn.addEventListener('click', () => {
            const tab = btn.dataset.tab;
            settingsNavItems.forEach((b) => {
                const isAct = b === btn;
                b.classList.toggle('active', isAct);
                b.setAttribute('aria-selected', String(isAct));
            });
            if (settingsTabModel) settingsTabModel.classList.toggle('active', tab === 'model');
            if (settingsTabOther) settingsTabOther.classList.toggle('active', tab === 'other');
        });
    });

    function toggleSettingsModal(forceState) {
        if (!settingsModal) return;
        const shouldOpen = (typeof forceState === 'boolean')
            ? forceState
            : !settingsModal.classList.contains('open');
        settingsModal.classList.toggle('open', shouldOpen);
        settingsModal.setAttribute('aria-hidden', String(!shouldOpen));
    }

    if (openSettingsBtn) {
        openSettingsBtn.addEventListener('click', () => toggleSettingsModal(true));
    }
    if (activeModelShortcut) {
        activeModelShortcut.addEventListener('click', () => toggleSettingsModal(true));
    }
    if (closeSettingsBtn) {
        closeSettingsBtn.addEventListener('click', () => toggleSettingsModal(false));
    }
    if (settingsModal) {
        settingsModal.addEventListener('click', (e) => {
            if (e.target === settingsModal) {
                toggleSettingsModal(false);
            }
        });
    }
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && settingsModal && settingsModal.classList.contains('open')) {
            toggleSettingsModal(false);
        }
    });

    function setSettingsStatus(text, isError = false, isLoading = false) {
        if (settingsLoadingDots) {
            settingsLoadingDots.classList.toggle('hidden', !isLoading);
        }
        if (!settingsStatusText) return;
        settingsStatusText.textContent = text;
        settingsStatusText.classList.toggle('error', isError);
    }

    function formatPct(val) {
        if (val === null || val === undefined) return '—';
        const num = Number(val);
        return Number.isInteger(num) ? `${num} %` : `${num.toFixed(1).replace('.', ',')} %`;
    }

    function renderModelOptions() {
        if (!modelOptionsList) return;
        modelOptionsList.innerHTML = '';

        for (const m of AVAILABLE_MODELS) {
            const isSelected = m.model_key === SELECTED_MODEL;
            const isDisabled = !m.available || isSwitchingModel;

            const row = document.createElement('label');
            row.className = 'model-radio-row';
            if (isSelected) row.classList.add('selected');
            if (isDisabled) row.classList.add('disabled');

            const left = document.createElement('span');
            left.className = 'model-radio-left';

            const radio = document.createElement('input');
            radio.type = 'radio';
            radio.name = 'kinesia_ai_model';
            radio.value = m.model_key;
            radio.checked = isSelected;
            radio.disabled = isDisabled;

            const nameSpan = document.createElement('span');
            nameSpan.className = 'model-option-name';
            nameSpan.textContent = m.label;

            left.appendChild(radio);
            left.appendChild(nameSpan);

            const metricsSpan = document.createElement('span');
            metricsSpan.className = 'model-option-metrics';
            metricsSpan.textContent = `Top-1 : ${formatPct(m.top1_pct)} · Top-3 : ${formatPct(m.top3_pct)}`;

            row.appendChild(left);
            row.appendChild(metricsSpan);

            radio.addEventListener('change', () => {
                if (radio.checked && m.model_key !== SELECTED_MODEL && m.available && !isSwitchingModel) {
                    selectModel(m.model_key);
                }
            });

            modelOptionsList.appendChild(row);
        }
    }

    async function selectModel(modelKey, silent = false) {
        if (!modelKey || isSwitchingModel) return;
        isSwitchingModel = true;
        renderModelOptions();
        if (!silent) {
            setSettingsStatus('Chargement du modèle', false, true);
        }

        try {
            const res = await fetch('/api/select_model', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    ...(CLIENT_UUID ? { 'X-Client-UUID': CLIENT_UUID } : {})
                },
                body: JSON.stringify({
                    uuid: CLIENT_UUID,
                    model: modelKey
                })
            });

            const data = await res.json();
            if (!res.ok) {
                setSettingsStatus(data.error || 'Erreur lors du changement de modèle.', true);
                return;
            }

            SELECTED_MODEL = data.selected_model;
            localStorage.setItem('kinesia_selected_model', SELECTED_MODEL);
            if (Array.isArray(data.models)) {
                AVAILABLE_MODELS = data.models;
            }
            setSettingsStatus(`Actif : ${data.label}`);
            updateActiveModelShortcut(data.label);
        } catch (err) {
            console.error('Erreur sélection modèle :', err);
            setSettingsStatus('Impossible de contacter le serveur.', true);
        } finally {
            isSwitchingModel = false;
            renderModelOptions();
        }
    }

    async function initUserSession() {
        try {
            const url = CLIENT_UUID ? `/api/init_session?uuid=${encodeURIComponent(CLIENT_UUID)}` : '/api/init_session';
            const res = await fetch(url);
            if (res.ok) {
                const data = await res.json();
                if (data.uuid) {
                    CLIENT_UUID = data.uuid;
                    localStorage.setItem('lsf_client_uuid', CLIENT_UUID);
                }
                if (Array.isArray(data.models)) {
                    AVAILABLE_MODELS = data.models;
                }
                const serverSelected = data.selected_model || data.default_model || '';
                const savedIsValid = SELECTED_MODEL && AVAILABLE_MODELS.some(m => m.model_key === SELECTED_MODEL && m.available);

                if (savedIsValid && SELECTED_MODEL !== serverSelected) {
                    renderModelOptions();
                    await selectModel(SELECTED_MODEL, true);
                } else {
                    SELECTED_MODEL = serverSelected;
                    if (SELECTED_MODEL) {
                        localStorage.setItem('kinesia_selected_model', SELECTED_MODEL);
                    }
                    renderModelOptions();
                    const activeInfo = AVAILABLE_MODELS.find(m => m.model_key === SELECTED_MODEL);
                    if (activeInfo) {
                        setSettingsStatus(`Actif : ${activeInfo.label}`);
                        updateActiveModelShortcut(activeInfo.label);
                    }
                }
            }
        } catch (err) {
            console.error('Erreur initialisation session UUID :', err);
            setSettingsStatus('Impossible de charger les modèles.', true);
        }
    }
    initUserSession();

    // --- Synthèse vocale (Web Speech API) ---
    const synth = window.speechSynthesis;
    let isMuted = false;
    window.currentUtterance = null;
    const isMacFirefox = navigator.userAgent.toLowerCase().includes('mac') && navigator.userAgent.toLowerCase().includes('firefox');

    function speakText(text, force = false) {
        if ((isMuted && !force) || !('speechSynthesis' in window)) return;

        let cleanText = text.trim();
        if (!cleanText) return;

        if (!isMacFirefox) {
            synth.cancel();
            cleanText = cleanText.replace(/[.,!?]+$/, '') + '...';
        }

        const utterance = new SpeechSynthesisUtterance(cleanText);
        utterance.lang = 'fr-FR';
        window.currentUtterance = utterance;

        if (isMacFirefox) {
            synth.speak(utterance);
        } else {
            setTimeout(() => {
                synth.speak(utterance);
            }, 150);
        }
    }

    function syncMuteState(muted) {
        isMuted = muted;
        if (audioBtn) {
            audioBtn.classList.toggle('muted', isMuted);
            audioBtn.setAttribute('aria-pressed', String(!isMuted));
        }
        if (settingsSpeechToggle) {
            settingsSpeechToggle.checked = !isMuted;
        }
        if (isMuted && !isMacFirefox && synth && synth.speaking) {
            synth.cancel();
        }
    }

    // --- Discussion ---
    function formatTimeNow() {
        const now = new Date();
        const hh = String(now.getHours()).padStart(2, '0');
        const mm = String(now.getMinutes()).padStart(2, '0');
        return `${hh}:${mm}`;
    }

    function createReplayButton(text, fromServer) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'replay-btn';
        btn.title = fromServer ? 'Réécouter' : 'Réécouter et rejouer l’animation';
        btn.setAttribute('aria-label', btn.title);
        btn.innerHTML = `
            <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                <path d="M15.54 8.46a5 5 0 0 1 0 7.07"></path>
            </svg>
        `;
        btn.addEventListener('click', () => {
            speakText(text, true);
            if (!fromServer && typeof window.playMessageAnimations === 'function') {
                window.playMessageAnimations(text, CLIENT_UUID);
            }
        });
        return btn;
    }

    function appendMessageToChat(text, fromServer = false) {
        const trimmed = (text || '').trim();
        if (!trimmed || !chatMessages) return;

        if (chatEmptyState) {
            chatEmptyState.style.display = 'none';
        }

        const existingMessages = chatMessages.querySelectorAll('.message-wrapper');

        const wrapper = document.createElement('div');
        wrapper.classList.add('message-wrapper', fromServer ? 'message-received' : 'message-sent');
        if (existingMessages.length === 0) {
            wrapper.classList.add('first-message');
        }

        const stack = document.createElement('div');
        stack.className = 'bubble-stack';

        const bubble = document.createElement('div');
        bubble.className = 'bubble';
        bubble.textContent = trimmed;

        const time = document.createElement('span');
        time.className = 'message-time';
        time.textContent = formatTimeNow();

        stack.appendChild(bubble);
        stack.appendChild(time);

        const replayBtn = createReplayButton(trimmed, fromServer);

        if (fromServer) {
            wrapper.appendChild(stack);
            wrapper.appendChild(replayBtn);
        } else {
            wrapper.appendChild(replayBtn);
            wrapper.appendChild(stack);
        }

        chatMessages.appendChild(wrapper);
        speakText(trimmed);
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function clearChatHistory() {
        if (!chatMessages) return;
        chatMessages.querySelectorAll('.message-wrapper').forEach((el) => el.remove());
        if (chatEmptyState) {
            chatEmptyState.style.display = '';
        }
    }

    function sendMessage() {
        if (!chatInput) return;
        const text = chatInput.value.trim();
        if (!text) return;

        appendMessageToChat(text, false);
        chatInput.value = '';

        if (typeof window.playMessageAnimations === 'function') {
            window.playMessageAnimations(text, CLIENT_UUID);
        }
    }

    if (chatInput) {
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter') {
                e.preventDefault();
                sendMessage();
            }
        });
    }

    if (submitBtn) {
        submitBtn.addEventListener('click', sendMessage);
    }

    if (audioBtn) {
        audioBtn.addEventListener('click', () => {
            syncMuteState(!isMuted);
        });
    }

    if (settingsSpeechToggle) {
        settingsSpeechToggle.addEventListener('change', () => {
            syncMuteState(!settingsSpeechToggle.checked);
        });
    }

    if (settingsMotionDetectToggle) {
        settingsMotionDetectToggle.addEventListener('change', () => {
            isClientMotionDetectionEnabled = settingsMotionDetectToggle.checked;
            localStorage.setItem('kinesia_client_motion_detect', String(isClientMotionDetectionEnabled));
            activeMotionStreak = 0;
            inactiveFramesCount = 0;

            if (!isClientMotionDetectionEnabled) {
                if (preRollFrames.length > 0) {
                    pendingFrames.push(...preRollFrames);
                    preRollFrames = [];
                }
                isStreamingActive = true;
                if (isMediaPipeReady) {
                    lastDisplayedActive = 'continuous';
                    setSignStatus('Flux continu vers le serveur…', 'signing');
                }
                setSettingsStatus('Détection de mouvement désactivée (flux continu actif).');
            } else {
                isStreamingActive = false;
                preRollFrames = [];
                if (pendingFrames.length > 0) {
                    sendGeometricBatch(true);
                }
                if (isMediaPipeReady) {
                    lastDisplayedActive = false;
                    setSignStatus('Prêt : signez devant la caméra', 'ready');
                }
                setSettingsStatus('Détection de mouvement côté navigateur activée.');
            }
        });
    }

    if (clearChatBtn) {
        clearChatBtn.addEventListener('click', clearChatHistory);
    }

    if (settingsClearChatBtn) {
        settingsClearChatBtn.addEventListener('click', () => {
            clearChatHistory();
            setSettingsStatus('Discussion effacée.');
        });
    }

    if (settingsResetBufferBtn) {
        settingsResetBufferBtn.addEventListener('click', async () => {
            pendingFrames = [];
            preRollFrames = [];
            isStreamingActive = !isClientMotionDetectionEnabled;
            activeMotionStreak = 0;
            inactiveFramesCount = 0;
            prevRightHand = null;
            prevLeftHand = null;
            if (isMediaPipeReady) {
                if (isClientMotionDetectionEnabled) {
                    lastDisplayedActive = false;
                    setSignStatus('Prêt : signez devant la caméra', 'ready');
                } else {
                    lastDisplayedActive = 'continuous';
                    setSignStatus('Flux continu vers le serveur…', 'signing');
                }
            }
            try {
                await fetch('/api/reset', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                        ...(CLIENT_UUID ? { 'X-Client-UUID': CLIENT_UUID } : {})
                    },
                    body: JSON.stringify({ uuid: CLIENT_UUID })
                });
                setSettingsStatus('Buffer de reconnaissance réinitialisé.');
            } catch (err) {
                setSettingsStatus('Erreur lors de la réinitialisation.', true);
            }
        });
    }

    // --- Extraction géométrique MediaPipe Holistic côté client ---
    function dist2D(a, b) {
        if (!a || !b) return 0.0;
        const dx = a[0] - b[0];
        const dy = a[1] - b[1];
        return Math.hypot(dx, dy);
    }

    function extractGeometricFrame(results) {
        const poseLm = results.poseLandmarks || null;
        const lhLm = results.leftHandLandmarks || null;
        const rhLm = results.rightHandLandmarks || null;

        let sh_y = 0.5;
        let neck = { x: 0.0, y: 0.0, z: 0.0 };
        let hasPose = false;

        if (poseLm && poseLm.length >= 33) {
            hasPose = true;
            sh_y = 0.5 * (poseLm[11].y + poseLm[12].y);
            neck = {
                x: 0.5 * (poseLm[11].x + poseLm[12].x),
                y: sh_y,
                z: 0.5 * (poseLm[11].z + poseLm[12].z)
            };
        }

        const hasRightHand = Boolean(rhLm && rhLm.length >= 21);
        const hasLeftHand = Boolean(lhLm && lhLm.length >= 21);

        let wrist_R = null, fingers_R = null;
        let wrist_L = null, fingers_L = null;
        const tipIndices = [4, 8, 12, 16, 20];

        if (hasRightHand) {
            wrist_R = [rhLm[0].x, rhLm[0].y, rhLm[0].z];
            let tx = 0, ty = 0, tz = 0;
            for (const idx of tipIndices) {
                tx += rhLm[idx].x;
                ty += rhLm[idx].y;
                tz += rhLm[idx].z;
            }
            fingers_R = [tx / 5.0, ty / 5.0, tz / 5.0];
        } else if (
            hasPose && poseLm[16] &&
            poseLm[16].visibility !== undefined && poseLm[16].visibility > 0.75 &&
            poseLm[16].x > 0.02 && poseLm[16].x < 0.98 &&
            poseLm[16].y > 0.02 && poseLm[16].y < 0.98
        ) {
            wrist_R = [poseLm[16].x, poseLm[16].y, poseLm[16].z];
            fingers_R = [...wrist_R];
        }

        if (hasLeftHand) {
            wrist_L = [lhLm[0].x, lhLm[0].y, lhLm[0].z];
            let tx = 0, ty = 0, tz = 0;
            for (const idx of tipIndices) {
                tx += lhLm[idx].x;
                ty += lhLm[idx].y;
                tz += lhLm[idx].z;
            }
            fingers_L = [tx / 5.0, ty / 5.0, tz / 5.0];
        } else if (
            hasPose && poseLm[15] &&
            poseLm[15].visibility !== undefined && poseLm[15].visibility > 0.75 &&
            poseLm[15].x > 0.02 && poseLm[15].x < 0.98 &&
            poseLm[15].y > 0.02 && poseLm[15].y < 0.98
        ) {
            wrist_L = [poseLm[15].x, poseLm[15].y, poseLm[15].z];
            fingers_L = [...wrist_L];
        }

        // Vitesse réelle uniquement sur des mains effectivement détectées (pas de saut Pose <-> Hands)
        let speedR = 0.0;
        if (hasRightHand) {
            if (prevRightHand) {
                const vWr = dist2D(wrist_R, prevRightHand.wrist) * TARGET_FPS;
                const vFg = dist2D(fingers_R, prevRightHand.fingers) * TARGET_FPS;
                speedR = Math.max(vWr, 0.75 * vFg);
            }
            prevRightHand = { wrist: wrist_R, fingers: fingers_R };
        } else {
            prevRightHand = null;
        }

        let speedL = 0.0;
        if (hasLeftHand) {
            if (prevLeftHand) {
                const vWr = dist2D(wrist_L, prevLeftHand.wrist) * TARGET_FPS;
                const vFg = dist2D(fingers_L, prevLeftHand.fingers) * TARGET_FPS;
                speedL = Math.max(vWr, 0.75 * vFg);
            }
            prevLeftHand = { wrist: wrist_L, fingers: fingers_L };
        } else {
            prevLeftHand = null;
        }

        const features_225 = new Array(225).fill(0.0);
        if (hasPose) {
            for (let i = 0; i < 33; i++) {
                features_225[i * 3]     = Number((poseLm[i].x - neck.x).toFixed(5));
                features_225[i * 3 + 1] = Number((poseLm[i].y - neck.y).toFixed(5));
                features_225[i * 3 + 2] = Number((poseLm[i].z - neck.z).toFixed(5));
            }
        }
        if (hasLeftHand) {
            const offset = 99;
            for (let i = 0; i < 21; i++) {
                features_225[offset + i * 3]     = Number((lhLm[i].x - neck.x).toFixed(5));
                features_225[offset + i * 3 + 1] = Number((lhLm[i].y - neck.y).toFixed(5));
                features_225[offset + i * 3 + 2] = Number((lhLm[i].z - neck.z).toFixed(5));
            }
        }
        if (hasRightHand) {
            const offset = 162;
            for (let i = 0; i < 21; i++) {
                features_225[offset + i * 3]     = Number((rhLm[i].x - neck.x).toFixed(5));
                features_225[offset + i * 3 + 1] = Number((rhLm[i].y - neck.y).toFixed(5));
                features_225[offset + i * 3 + 2] = Number((rhLm[i].z - neck.z).toFixed(5));
            }
        }

        const margin = 0.18;
        const rInSpace = hasRightHand && wrist_R !== null && wrist_R[1] < (sh_y + margin) && wrist_R[1] > 0.06;
        const lInSpace = hasLeftHand && wrist_L !== null && wrist_L[1] < (sh_y + margin) && wrist_L[1] > 0.06;
        const isMoving =
            (rInSpace && speedR > MOTION_SPEED_THRESH) ||
            (lInSpace && speedL > MOTION_SPEED_THRESH) ||
            (hasRightHand && speedR > FAST_MOTION_THRESH) ||
            (hasLeftHand && speedL > FAST_MOTION_THRESH);

        return {
            frameData: {
                wrist_R,
                wrist_L,
                fingers_R,
                fingers_L,
                sh_y: Number(sh_y.toFixed(5)),
                is_blank: !hasPose && !hasLeftHand && !hasRightHand,
                features_225
            },
            isSigningActive: isMoving
        };
    }

    async function sendGeometricBatch(flushNow = false) {
        if (isSendingBatch && !flushNow) return;
        if (pendingFrames.length === 0 && !flushNow) return;

        const framesToSend = pendingFrames.splice(0, pendingFrames.length);
        isSendingBatch = true;

        try {
            const response = await fetch('/api/stream_landmarks', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-Client-UUID': CLIENT_UUID
                },
                body: JSON.stringify({
                    uuid: CLIENT_UUID,
                    client_id: CLIENT_UUID,
                    fps: TARGET_FPS,
                    ...(SELECTED_MODEL ? { model: SELECTED_MODEL } : {}),
                    flush: flushNow,
                    frames: framesToSend
                })
            });

            if (response.ok) {
                const data = await response.json();
                if (data.uuid && data.uuid !== CLIENT_UUID) {
                    CLIENT_UUID = data.uuid;
                    localStorage.setItem('lsf_client_uuid', CLIENT_UUID);
                }
                if (data.new_words && data.new_words.length > 0) {
                    for (const word of data.new_words) {
                        appendMessageToChat(word, true);
                    }
                }
            }
        } catch (err) {
            console.error('Erreur envoi géométrique au serveur Flask :', err);
        } finally {
            isSendingBatch = false;
        }
    }

    // --- MediaPipe Holistic côté client ---
    const holistic = new Holistic({
        locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/holistic/${file}`
    });

    holistic.setOptions({
        modelComplexity: 1,
        smoothLandmarks: true,
        enableSegmentation: false,
        refineFaceLandmarks: false,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    let lastDisplayedActive = null;

    holistic.onResults((results) => {
        if (!isMediaPipeReady) {
            isMediaPipeReady = true;
            video.style.display = 'block';
            if (cameraPlaceholder) cameraPlaceholder.style.display = 'none';
            setStageLoading(false);
            setChatStartupReady(true);
            if (isClientMotionDetectionEnabled) {
                setSignStatus('Prêt : signez devant la caméra', 'ready');
                lastDisplayedActive = false;
            } else {
                setSignStatus('Flux continu vers le serveur…', 'signing');
                lastDisplayedActive = 'continuous';
            }
        }

        const now = performance.now();
        if (now - lastCaptureTs < FRAME_INTERVAL_MS) return;
        lastCaptureTs = now;

        const { frameData, isSigningActive } = extractGeometricFrame(results);

        if (!isClientMotionDetectionEnabled) {
            isStreamingActive = true;
            activeMotionStreak = 0;
            inactiveFramesCount = 0;
            if (lastDisplayedActive !== 'continuous') {
                lastDisplayedActive = 'continuous';
                setSignStatus('Flux continu vers le serveur…', 'signing');
            }
            pendingFrames.push(frameData);
            if (pendingFrames.length >= BATCH_SEND_SIZE) {
                sendGeometricBatch(false);
            }
            return;
        }

        if (isSigningActive) {
            activeMotionStreak++;
            inactiveFramesCount = 0;
            if (!isStreamingActive && activeMotionStreak >= MIN_MOTION_STREAK) {
                isStreamingActive = true;
                if (preRollFrames.length > 0) {
                    pendingFrames.push(...preRollFrames);
                    preRollFrames = [];
                }
            }
        } else {
            activeMotionStreak = 0;
            inactiveFramesCount++;
        }

        if (isStreamingActive !== lastDisplayedActive) {
            lastDisplayedActive = isStreamingActive;
            if (isStreamingActive) {
                setSignStatus('Signe en cours…', 'signing');
            } else {
                setSignStatus('Prêt : signez devant la caméra', 'ready');
            }
        }

        if (isStreamingActive) {
            pendingFrames.push(frameData);
            if (inactiveFramesCount >= IDLE_FLUSH_FRAMES) {
                isStreamingActive = false;
                if (lastDisplayedActive !== false) {
                    lastDisplayedActive = false;
                    setSignStatus('Prêt : signez devant la caméra', 'ready');
                }
                sendGeometricBatch(true);
            } else if (pendingFrames.length >= BATCH_SEND_SIZE) {
                sendGeometricBatch(false);
            }
        } else {
            preRollFrames.push(frameData);
            if (preRollFrames.length > PRE_ROLL_MAX_FRAMES) {
                preRollFrames.shift();
            }
        }
    });

    async function processVideoLoop() {
        if (video.readyState >= 2 && !video.paused && !video.ended && !isProcessingFrame) {
            isProcessingFrame = true;
            try {
                await holistic.send({ image: video });
            } catch (err) {
                console.error('Erreur MediaPipe Holistic :', err);
            } finally {
                isProcessingFrame = false;
            }
        }
        requestAnimationFrame(processVideoLoop);
    }

    async function initCamera() {
        if (currentStream) {
            currentStream.getTracks().forEach(track => track.stop());
        }

        try {
            if (cameraLabel) cameraLabel.textContent = 'Chargement caméra';
            if (cameraLoadingDots) cameraLoadingDots.classList.remove('hidden');
            if (cameraPlaceholder) cameraPlaceholder.style.display = 'flex';
            if (!isMediaPipeReady) {
                setStageLoading(true, 'Initialisation de la reconnaissance');
                setSignStatus('Initialisation de la détection', 'loading');
            }

            const constraints = {
                video: { facingMode: currentFacingMode },
                audio: false
            };
            currentStream = await navigator.mediaDevices.getUserMedia(constraints);
            video.srcObject = currentStream;

            if (isMediaPipeReady) {
                video.style.display = 'block';
                if (cameraPlaceholder) cameraPlaceholder.style.display = 'none';
            }

            video.style.transform = (currentFacingMode === 'user') ? 'scaleX(-1)' : 'scaleX(1)';

            video.onloadeddata = () => {
                requestAnimationFrame(processVideoLoop);
            };
        } catch (err) {
            console.error("Erreur d'accès à la caméra : ", err);
            if (cameraLabel) cameraLabel.textContent = 'Caméra indisponible';
            if (cameraLoadingDots) cameraLoadingDots.classList.add('hidden');
            if (cameraPlaceholder) cameraPlaceholder.style.display = 'flex';
            video.style.display = 'none';
            setStageLoading(false);
            setChatStartupReady(false);
            setSignStatus('Caméra non détectée ou accès refusé', 'error');
        }
    }

    initCamera();

    if (switchCameraBtn) {
        switchCameraBtn.addEventListener('click', () => {
            currentFacingMode = (currentFacingMode === 'user') ? 'environment' : 'user';
            initCamera();
        });
    }

});
