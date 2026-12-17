import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// 1. Cible le conteneur HTML
const container = document.getElementById('avatarContainer');

// 2. Scène et Caméra
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 0.1, 1000);
// VOS CONTRAINTES DE CAMÉRA :
camera.position.set(0, 0, 4);

// 3. Moteur de rendu WebGL
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(window.devicePixelRatio);
container.appendChild(renderer.domElement);

// 4. Éclairage
const ambientLight = new THREE.AmbientLight(0xffffff, 2.5);
scene.add(ambientLight);

const directionalLight = new THREE.DirectionalLight(0xffffff, 3);
directionalLight.position.set(2, 2, 5);
scene.add(directionalLight);

// 5. Contrôles de navigation
const controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = false;

// --- NOUVELLES VARIABLES D'ANIMATION ---
let mixer;
const clock = new THREE.Clock();
const actions = {}; 
let currentAction = null;

// 7. Chargement du modèle .glb
const loader = new GLTFLoader();

// Fichier centralisé dans server/poses/ :
loader.load(
    '../server/poses/main_animation_colle.glb',
    (gltf) => {
        const model = gltf.scene;

        model.traverse((child) => {
            if (child.isMesh && child.material) {
                child.material.side = THREE.DoubleSide; 
            }
        });

        // Auto-Centrage et Auto-Échelle
        const box = new THREE.Box3().setFromObject(model);
        const size = box.getSize(new THREE.Vector3());
        const center = box.getCenter(new THREE.Vector3());

        // 1. Centrage théorique
        model.position.sub(center);

        // 2. Ajustement de la taille dans le cadre
        const maxDim = Math.max(size.x, size.y, size.z);
        if (maxDim > 0) {
            // VOTRE CONTRAINTE DE TAILLE :
            const desiredSize = 1.5; 
            model.scale.setScalar(desiredSize / maxDim);
        }

        // 3. Offset manuel pour recentrer visuellement
        // VOS CONTRAINTES DE POSITION :
        model.position.x -= 1; 
        model.position.y += 1.2; 

        scene.add(model);

        // --- CHARGEMENT DU CATALOGUE D'ANIMATIONS BLENDER ---
        if (gltf.animations && gltf.animations.length > 0) {
            mixer = new THREE.AnimationMixer(model);
            
            gltf.animations.forEach((clip) => {
                actions[clip.name] = mixer.clipAction(clip);
                
                // Règle l'animation pour qu'elle s'arrête à la fin (ne boucle pas indéfiniment)
                actions[clip.name].setLoop(THREE.LoopOnce);
                actions[clip.name].clampWhenFinished = true; 
            });
            
            console.log("Animations prêtes :", Object.keys(actions));

            // Test automatique au chargement de la page
            setTimeout(() => {
                playSign('Action'); // Déclenche l'animation
            }, 500);
        } else {
            console.warn("Aucune animation trouvée dans le fichier GLB.");
        }
    },
    undefined,
    (error) => console.error('Erreur de chargement GLB :', error)
);

// 8. Responsive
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

// --- FONCTION POUR JOUER UN GESTE DEPUIS script.js ---
export function playSign(signName) {
    const nextAction = actions[signName];
    if (!nextAction) {
        console.warn(`L'animation "${signName}" n'existe pas.`);
        return;
    }

    if (currentAction && currentAction !== nextAction) {
        currentAction.fadeOut(0.3);
    }

    nextAction.reset();
    nextAction.fadeIn(currentAction ? 0.3 : 0);
    nextAction.play();
    
    currentAction = nextAction;
}
window.playSign = playSign;

// --- BOUCLE DE RENDU MISE À JOUR ---
function animate() {
    requestAnimationFrame(animate);

    // Fait avancer le moteur d'animation à chaque frame
    if (mixer) {
        mixer.update(clock.getDelta());
    }

    controls.update();
    renderer.render(scene, camera);
}

animate();
