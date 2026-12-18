import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 1. Conteneur HTML de l'avatar 3D
const container = document.getElementById('avatarContainer');

// 2. Scène et Caméra
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
camera.position.set(0, -1.5, 3.55);

// 3. Moteur de rendu WebGL
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
if (container) {
    container.appendChild(renderer.domElement);
}

// 4. Éclairage
const ambientLight = new THREE.AmbientLight(0xffffff, 2.5);
scene.add(ambientLight);

const directionalLight = new THREE.DirectionalLight(0xffffff, 3);
directionalLight.position.set(2, 2, 5);
scene.add(directionalLight);

// 5. Contrôles de navigation
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;
controls.target.set(0, 0, 0);

// Badge discret indiquant le mot en cours d'animation
let statusBadge = null;
if (container) {
    statusBadge = document.createElement('div');
    statusBadge.className = 'avatar-status-badge';
    statusBadge.style.display = 'none';
    container.appendChild(statusBadge);
}

function setAvatarBadge(text, autoHideMs = 0) {
    if (!statusBadge) return;
    if (statusBadge._hideTimer) {
        clearTimeout(statusBadge._hideTimer);
        statusBadge._hideTimer = null;
    }
    if (!text) {
        statusBadge.style.display = 'none';
        return;
    }
    statusBadge.textContent = text;
    statusBadge.style.display = 'block';
    if (autoHideMs > 0) {
        statusBadge._hideTimer = setTimeout(() => {
            statusBadge.style.display = 'none';
        }, autoHideMs);
    }
}

// 6. Variables d'état : avatar de base (/poses/garcon_bonjour.glb) + overlays externes (/api/get_pose)
const loader = new GLTFLoader();
const clock = new THREE.Clock();

let baseModel = null;
let baseMixer = null;
const actions = {};
const signActionKeys = [];
let currentAction = null;
let signQueue = [];
let isPlayingSequence = false;

let externalModel = null;
let externalMixer = null;
let activePlaybackToken = 0;

function normalizeText(str) {
    return (str || '')
        .normalize('NFKD')
        .replace(/[\u0300-\u036f]/g, '')
        .toLowerCase()
        .replace(/[_'-]+/g, ' ')
        .replace(/\s+/g, ' ')
        .trim();
}

function isRealSignClip(clipName) {
    if (!clipName) return false;
    // Ignore les pistes internes d'os Blender (ex: Body_00_...Action.002, LeftHand_...Action.002)
    return !/action\.\d+$/i.test(clipName) && !/^(body|face|lefthand|righthand)_\d+_/i.test(clipName);
}

function findEmbeddedSignKey(query) {
    const qNorm = normalizeText(query);
    if (!qNorm) return null;
    return signActionKeys.find((key) => normalizeText(key) === qNorm) || null;
}

function clearExternalModel() {
    if (externalMixer) {
        externalMixer.stopAllAction();
        externalMixer = null;
    }
    if (externalModel) {
        scene.remove(externalModel);
        externalModel.traverse((child) => {
            if (child.isMesh) {
                if (child.geometry) child.geometry.dispose();
                if (child.material) {
                    if (Array.isArray(child.material)) {
                        child.material.forEach((m) => m.dispose());
                    } else {
                        child.material.dispose();
                    }
                }
            }
        });
        externalModel = null;
    }
    if (baseModel) {
        baseModel.visible = true;
    }
}

// 7. Chargement du personnage 3D par défaut (reste affiché en pose initiale au repos)
loader.load(
    '/poses/garcon_bonjour.glb',
    (gltf) => {
        const model = gltf.scene;
        model.traverse((child) => {
            if (child.isMesh && child.material) {
                child.material.side = THREE.DoubleSide;
            }
        });

        // Auto-centrage et auto-échelle calibrés pour le personnage
        const box = new THREE.Box3().setFromObject(model);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());
        model.position.sub(center);

        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0) {
            const desiredSize = 3.5;
            model.scale.setScalar(desiredSize / maxDim);
        }

        model.position.x += 0;
        model.position.y -= 4.0;

        scene.add(model);
        baseModel = model;

        // Chargement du catalogue d'animations Blender intégrées
        if (gltf.animations && gltf.animations.length > 0) {
            baseMixer = new THREE.AnimationMixer(model);
            gltf.animations.forEach((clip) => {
                const action = baseMixer.clipAction(clip);
                action.setLoop(THREE.LoopOnce, 1);
                action.clampWhenFinished = true;
                actions[clip.name] = action;
                if (isRealSignClip(clip.name)) {
                    signActionKeys.push(clip.name);
                }
            });

            // Enchaînement automatique pour la file playSign / triggerSignsFromText
            baseMixer.addEventListener('finished', (event) => {
                if (!isPlayingSequence) return;
                if (signQueue.length > 0) {
                    const nextSign = signQueue.shift();
                    playSign(nextSign);
                } else {
                    isPlayingSequence = false;
                    if (event.action) {
                        event.action.fadeOut(0.5);
                    }
                    setAvatarBadge('', 0);
                }
            });

            console.log('[Avatar] Personnage prêt. Signes intégrés :', signActionKeys);
        } else {
            console.warn('[Avatar] Aucune animation trouvée dans /poses/garcon_bonjour.glb.');
        }
    },
    undefined,
    (error) => console.error('[Avatar] Erreur de chargement GLB :', error)
);

// 8. Joue une animation précise intégrée sur le personnage de base
export function playSign(signName) {
    const exactName =
        Object.keys(actions).find((key) => key.toLowerCase() === (signName || '').toLowerCase()) ||
        findEmbeddedSignKey(signName);

    const nextAction = exactName ? actions[exactName] : null;
    if (!nextAction) {
        console.warn(`[Avatar] L'animation "${signName}" n'existe pas dans le modèle de base.`);
        return false;
    }

    clearExternalModel();
    if (baseModel) {
        baseModel.visible = true;
    }

    if (currentAction && currentAction !== nextAction) {
        currentAction.fadeOut(0.3);
    }

    setAvatarBadge(exactName.replace(/_/g, ' '));
    nextAction.reset();
    nextAction.fadeIn(currentAction ? 0.3 : 0);
    nextAction.play();
    currentAction = nextAction;
    return true;
}
window.playSign = playSign;

// Joue une animation intégrée et retourne une Promise résolue à la fin du clip
function playEmbeddedSignAsync(signKey, token) {
    return new Promise((resolve) => {
        const nextAction = actions[signKey];
        if (!nextAction || !baseMixer) {
            resolve({ status: 'not_found', word: signKey });
            return;
        }
        if (token !== activePlaybackToken) {
            resolve({ status: 'cancelled' });
            return;
        }

        clearExternalModel();
        if (baseModel) {
            baseModel.visible = true;
        }

        if (currentAction && currentAction !== nextAction) {
            currentAction.fadeOut(0.3);
        }

        const displayLabel = signKey.replace(/_/g, ' ');
        setAvatarBadge(displayLabel);

        nextAction.reset();
        nextAction.fadeIn(currentAction ? 0.3 : 0);
        nextAction.play();
        currentAction = nextAction;

        const durationSec = nextAction.getClip ? nextAction.getClip().duration : 1.5;
        let settled = false;

        const finish = (cancelled = false) => {
            if (settled) return;
            settled = true;
            baseMixer.removeEventListener('finished', onFinished);
            if (!cancelled && token === activePlaybackToken) {
                nextAction.fadeOut(0.5);
            }
            resolve({ status: cancelled ? 'cancelled' : 'played', word: signKey, source: 'embedded' });
        };

        const onFinished = (event) => {
            if (event.action === nextAction) {
                finish(token !== activePlaybackToken);
            }
        };

        baseMixer.addEventListener('finished', onFinished);
        setTimeout(() => finish(token !== activePlaybackToken), Math.max(500, Math.ceil((durationSec + 0.35) * 1000)));
    });
}

// Charge et joue un fichier GLB/GLTF externe récupéré depuis /api/get_pose
function loadAndPlayExternalGltf(arrayBuffer, token) {
    return new Promise((resolve, reject) => {
        loader.parse(
            arrayBuffer,
            '',
            (gltf) => {
                if (token !== activePlaybackToken) {
                    resolve({ status: 'cancelled' });
                    return;
                }

                clearExternalModel();
                if (baseModel) {
                    baseModel.visible = false;
                }

                const model = gltf.scene;
                model.traverse((child) => {
                    if (child.isMesh && child.material) {
                        child.material.side = THREE.DoubleSide;
                    }
                });

                const initialBox = new THREE.Box3().setFromObject(model);
                const size = initialBox.getSize(new THREE.Vector3());
                const maxDim = Math.max(size.x, size.y, size.z);
                if (maxDim > 0) {
                    model.scale.setScalar(2.0 / maxDim);
                }
                const scaledBox = new THREE.Box3().setFromObject(model);
                const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
                model.position.sub(scaledCenter);

                scene.add(model);
                externalModel = model;

                if (gltf.animations && gltf.animations.length > 0) {
                    externalMixer = new THREE.AnimationMixer(model);
                    let maxDurationSec = 0;

                    gltf.animations.forEach((clip) => {
                        const action = externalMixer.clipAction(clip);
                        action.setLoop(THREE.LoopOnce, 1);
                        action.clampWhenFinished = true;
                        action.reset();
                        action.play();
                        if (clip.duration > maxDurationSec) {
                            maxDurationSec = clip.duration;
                        }
                    });

                    let settled = false;
                    const finish = () => {
                        if (settled) return;
                        settled = true;
                        clearExternalModel();
                        resolve({ status: 'played', animations: gltf.animations.length, source: 'api_pose' });
                    };

                    externalMixer.addEventListener('finished', finish);
                    setTimeout(finish, Math.max(500, Math.ceil((maxDurationSec + 0.3) * 1000)));
                } else {
                    setTimeout(() => {
                        clearExternalModel();
                        resolve({ status: 'displayed_static', animations: 0, source: 'api_pose' });
                    }, 1200);
                }
            },
            (error) => reject(error)
        );
    });
}

/**
 * Joue un mot unique :
 * 1. Utilise l'animation intégrée du personnage de base si elle existe (transition fluide).
 * 2. Sinon interroge GET /api/get_pose?word=...&uuid=... pour jouer le GLB correspondant dans /poses.
 */
export async function playWordAnimation(word, clientUuid = '', token = activePlaybackToken) {
    const cleanWord = (word || '').trim();
    if (!cleanWord) return { status: 'empty' };

    const embeddedKey = findEmbeddedSignKey(cleanWord);
    if (embeddedKey) {
        return playEmbeddedSignAsync(embeddedKey, token);
    }

    const params = new URLSearchParams({ word: cleanWord });
    if (clientUuid) {
        params.set('uuid', clientUuid);
    }

    const headers = {};
    if (clientUuid) {
        headers['X-Client-UUID'] = clientUuid;
    }

    const response = await fetch(`/api/get_pose?${params.toString()}`, {
        method: 'GET',
        headers,
    });

    if (token !== activePlaybackToken) {
        return { status: 'cancelled' };
    }

    if (response.status === 404) {
        return { status: 'not_found', word: cleanWord };
    }

    if (!response.ok) {
        console.error(`[Avatar] Erreur HTTP ${response.status} lors du chargement de "${cleanWord}".`);
        return { status: 'error', word: cleanWord };
    }

    const filename = response.headers.get('X-Pose-Filename') || `${cleanWord}.glb`;
    const lowerName = filename.toLowerCase();

    setAvatarBadge(cleanWord);

    if (lowerName.endsWith('.glb') || lowerName.endsWith('.gltf')) {
        const buffer = await response.arrayBuffer();
        const result = await loadAndPlayExternalGltf(buffer, token);
        return { ...result, word: cleanWord, filename };
    }

    return { status: 'unsupported_format', word: cleanWord, filename };
}

/**
 * Extrait dans l'ordre les expressions intégrées (ex: "bonjour", "ça va" -> "ca_va")
 * et les mots individuels d'un message texte.
 */
function tokenizeMessageForAvatar(messageText) {
    const normMessage = normalizeText(messageText);
    if (!normMessage) return [];

    // 1. Repère d'abord les expressions multi-mots correspondant aux clips intégrés (ex: "ca va")
    const phraseMatches = [];
    for (const key of signActionKeys) {
        const keyNorm = normalizeText(key);
        if (!keyNorm || !keyNorm.includes(' ')) continue;
        const escaped = keyNorm.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const regex = new RegExp(`(?:^|\\s)(${escaped})(?=\\s|$)`, 'g');
        let m;
        while ((m = regex.exec(normMessage)) !== null) {
            const start = m.index + (m[0].length - m[1].length);
            phraseMatches.push({ start, end: start + m[1].length, token: key });
        }
    }
    phraseMatches.sort((a, b) => a.start - b.start);

    // 2. Parcours linéaire pour conserver l'ordre exact des expressions et des mots restants
    const items = [];
    let cursor = 0;
    const pushWords = (slice) => {
        slice
            .split(/\s+/)
            .map((w) => w.replace(/^[.,!?;:()[\]"'«»]+|[.,!?;:()[\]"'«»]+$/g, ''))
            .filter((w) => w.length > 0)
            .forEach((w) => items.push(w));
    };

    for (const pm of phraseMatches) {
        if (pm.start < cursor) continue;
        pushWords(normMessage.slice(cursor, pm.start));
        items.push(pm.token);
        cursor = pm.end;
    }
    pushWords(normMessage.slice(cursor));
    return items;
}

/**
 * Analyse un message texte (envoyé depuis le chat) et enchaîne les animations
 * correspondantes : clips intégrés du personnage de base + fichiers /poses via /api/get_pose.
 */
export async function playMessageAnimations(messageText, clientUuid = '') {
    const items = tokenizeMessageForAvatar(messageText);
    if (items.length === 0) return;

    // Annule toute séquence précédente proprement
    signQueue = [];
    isPlayingSequence = false;
    const token = ++activePlaybackToken;

    let playedCount = 0;

    for (const item of items) {
        if (token !== activePlaybackToken) return;
        try {
            const res = await playWordAnimation(item, clientUuid, token);
            if (res.status === 'cancelled') return;
            if (res.status === 'played' || res.status === 'displayed_static') {
                playedCount++;
            }
        } catch (err) {
            console.error(`[Avatar] Erreur pendant l'animation de "${item}" :`, err);
        }
    }

    if (token === activePlaybackToken) {
        if (playedCount === 0) {
            setAvatarBadge('Aucune animation trouvée', 2200);
        } else {
            setAvatarBadge('', 0);
        }
    }
}

// Compatibilité avec triggerSignsFromText(messageText)
export function triggerSignsFromText(messageText) {
    if (!messageText || signActionKeys.length === 0) return;
    const normMsg = normalizeText(messageText);
    const matches = [];

    signActionKeys.forEach((signName) => {
        const keyNorm = normalizeText(signName);
        if (!keyNorm) return;
        const escaped = keyNorm.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const regex = new RegExp(`(?:^|\\s)(${escaped})(?=\\s|$)`, 'g');
        let match;
        while ((match = regex.exec(normMsg)) !== null) {
            matches.push({ index: match.index, name: signName });
        }
    });

    if (matches.length === 0) return;
    matches.sort((a, b) => a.index - b.index);
    signQueue.push(...matches.map((m) => m.name));

    if (!isPlayingSequence) {
        isPlayingSequence = true;
        playSign(signQueue.shift());
    }
}

window.playWordAnimation = playWordAnimation;
window.playMessageAnimations = playMessageAnimations;
window.triggerSignsFromText = triggerSignsFromText;

// 9. Responsive ResizeObserver sur #avatarContainer
if (container) {
    const resizeObserver = new ResizeObserver(() => {
        const width = container.clientWidth;
        const height = container.clientHeight;
        if (width > 0 && height > 0) {
            camera.aspect = width / height;
            camera.updateProjectionMatrix();
            renderer.setSize(width, height);
        }
    });
    resizeObserver.observe(container);
}

// 10. Boucle de rendu Three.js
function animate() {
    requestAnimationFrame(animate);
    const delta = clock.getDelta();

    if (baseMixer) {
        baseMixer.update(delta);
    }
    if (externalMixer) {
        externalMixer.update(delta);
    }

    controls.update();
    renderer.render(scene, camera);
}

animate();
