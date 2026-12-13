document.addEventListener('DOMContentLoaded', () => {
    
    // --- Gestion de la Caméra ---
    const video = document.getElementById('videoElement');
    const cameraLabel = document.getElementById('cameraLabel');
    const switchCameraBtn = document.getElementById('switchCameraBtn');

    let currentStream = null;
    let currentFacingMode = 'user'; // 'user' = avant, 'environment' = arrière

    async function initCamera() {
        // Si une caméra tourne déjà, on coupe ses pistes (indispensable sur mobile)
        if (currentStream) {
            currentStream.getTracks().forEach(track => track.stop());
        }

        try {
            const constraints = {
                video: { facingMode: currentFacingMode },
                audio: false
            };
            currentStream = await navigator.mediaDevices.getUserMedia(constraints);
            video.srcObject = currentStream;
            video.style.display = 'block'; 
            cameraLabel.style.display = 'none'; 
            
            // Annuler l'effet miroir si on utilise la caméra arrière
            if (currentFacingMode === 'user') {
                video.style.transform = 'scaleX(-1)';
            } else {
                video.style.transform = 'scaleX(1)';
            }
        } catch (err) {
            console.error("Erreur d'accès à la caméra : ", err);
            cameraLabel.innerText = "Caméra inaccessible";
            cameraLabel.style.display = 'block';
            video.style.display = 'none';
        }
    }

initCamera();

// Écouteur pour le bouton de basculement
if (switchCameraBtn) {
    switchCameraBtn.addEventListener('click', () => {
        // Inverse le mode actuel
        currentFacingMode = (currentFacingMode === 'user') ? 'environment' : 'user';
        initCamera();
    });
}


    initCamera();

    // --- Synthèse Vocale (Web Speech API) ---
    const synth = window.speechSynthesis;
    let isMuted = false;
    window.currentUtterance = null; 

    // Détection stricte Firefox + Mac
    const isMacFirefox = navigator.userAgent.toLowerCase().includes('mac') && navigator.userAgent.toLowerCase().includes('firefox');

    function speakText(text, force = false) {
        if ((isMuted && !force) || !('speechSynthesis' in window)) return;

        let cleanText = text.trim();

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

    // --- Gestion du Chat ---
    const chatInput = document.getElementById('chatInput');
    const audioBtn = document.getElementById('audioBtn');
    const submitBtn = document.getElementById('submitBtn');
    const chatMessages = document.getElementById('chatMessages');

    function sendMessage() {
        const text = chatInput.value.trim();
        if (text === '') return;

        const messageWrapper = document.createElement('div');
        messageWrapper.classList.add('message-wrapper', 'message-sent');
        
        messageWrapper.innerHTML = `
            <button class="replay-btn" title="Réécouter le message">
                <svg viewBox="0 0 24 24" width="16" height="16" fill="currentColor">
                    <path d="M3 9v6h4l5 5V4L7 9H3zm13.5 3c0-1.77-1.02-3.29-2.5-4.03v8.05c1.48-.74 2.5-2.26 2.5-4.02z"/>
                </svg>
            </button>
            <div class="bubble">${text}</div>
            <div class="avatar"></div>
        `;

        const replayBtn = messageWrapper.querySelector('.replay-btn');
        replayBtn.addEventListener('click', () => {
            speakText(text, true);
        });

        chatMessages.appendChild(messageWrapper);
        speakText(text);

        chatInput.value = ''; 
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    chatInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            sendMessage();
        }
    });

    if (submitBtn) {
        submitBtn.addEventListener('click', sendMessage);
    }

    if (audioBtn) {
        audioBtn.addEventListener('click', () => {
            isMuted = !isMuted;

            if (isMuted) {
                if (!isMacFirefox && synth.speaking) {
                    synth.cancel(); 
                }
                audioBtn.classList.add('muted');
            } else {
                audioBtn.classList.remove('muted');
            }
        });
    }

    // --- Gestion du scroll (Top Bar) ---
    const topBar = document.querySelector('.top-bar');

    window.addEventListener('scroll', () => {
        if (window.scrollY > 20) {
            topBar.classList.add('scrolled');
        } else {
            topBar.classList.remove('scrolled');
        }
    });

    // --- Gestion du Menu Déroulant Profil ---
    const profileBtn = document.getElementById('profileBtn');
    const profileDropdown = document.getElementById('profileDropdown');

    if (profileBtn && profileDropdown) {
        profileBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            profileDropdown.classList.toggle('show');
        });

        document.addEventListener('click', (e) => {
            if (!profileDropdown.contains(e.target) && !profileBtn.contains(e.target)) {
                profileDropdown.classList.remove('show');
            }
        });
    }

});
