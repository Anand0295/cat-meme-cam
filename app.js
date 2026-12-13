import {
  HandLandmarker,
  FaceLandmarker,
  FilesetResolver,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const GESTURE_MEMES = {
  default: ["memes/pokercat.jpg"],
  rockstar: ["memes/cat.jpg"],
  oneFingerUp: ["memes/profcat.jpg", "memes/professorcat.jpg"],
  fist: ["memes/punchcat.jpg"],
  shhh: ["memes/shhcat.jpg"],
  twoFingersTogether: [
    "memes/uwucat.jpg",
    "memes/uwucatt.jpg",
    "memes/fingers together muehehe .jpg",
  ],
  handCoverFace: ["memes/hand cover face .jpg"],
  crashOutCat: ["memes/crashout cat .jpg"],
  twoHandsOnHead: ["memes/two hands on head .jpg"],
  handStretchedOut: ["memes/hand stretched out, palm facing up .jpg"],
  sideEyeCat: ["memes/side eye cat.jpg"],
};

const STABLE_FRAMES_REQUIRED = 5;
const DEFAULT_FALLBACK_MS = 600;
const FACE_STALE_MS = 1200;
const SIDE_EYE_YAW_DEG = 15.0;
const HAND_COVER_FACE_DIST_FACE_LOST = 1.3;
const HAND_COVER_FACE_DIST_FACE_SEEN = 0.7;

const video = document.getElementById("video");
const memeImg = document.getElementById("memeImg");
const debugHud = document.getElementById("debugHud");
const camPlaceholder = document.getElementById("cam-placeholder");
const gesturePills = document.getElementById("gesture-pills");

let handLandmarker;
let faceLandmarker;
let lastVideoTime = -1;
let currentGesture = "default";
let candidateGesture = "default";
let candidateStreak = 0;
let lastNonDefaultAt = performance.now();
let lastFace = null;
let lastFaceSeenThisFrame = false;
let lastYawDebug = 0;
let running = false;

Object.keys(GESTURE_MEMES).forEach((key) => {
  const btn = document.createElement("button");
  btn.className = "pill" + (key === "default" ? " active" : "");
  btn.textContent = key;
  btn.addEventListener("click", () => {
    setMeme(key);
    debugHud.textContent = `preview: ${key}`;
  });
  gesturePills.appendChild(btn);
});

function setMeme(gesture) {
  currentGesture = gesture;
  const options = GESTURE_MEMES[gesture] || GESTURE_MEMES.default;
  const chosen = options[Math.floor(Math.random() * options.length)];
  memeImg.src = chosen;
  document.querySelectorAll(".pill").forEach((p) => {
    p.classList.toggle("active", p.textContent === gesture);
  });
}

function vec(a, b) {
  return { x: b.x - a.x, y: b.y - a.y, z: (b.z || 0) - (a.z || 0) };
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

function angleDeg(v1, v2) {
  const dot = v1.x * v2.x + v1.y * v2.y + v1.z * v2.z;
  const m1 = Math.hypot(v1.x, v1.y, v1.z);
  const m2 = Math.hypot(v2.x, v2.y, v2.z);
  if (m1 < 1e-9 || m2 < 1e-9) return 180;
  return (Math.acos(Math.min(1, Math.max(-1, dot / (m1 * m2)))) * 180) / Math.PI;
}

function fingerExtended(lm, mcp, pip, tip) {
  return angleDeg(vec(lm[mcp], lm[pip]), vec(lm[pip], lm[tip])) < 58;
}

function yawFromTransformMatrix(matrixData) {
  const r00 = matrixData[0];
  const r10 = matrixData[4];
  const r20 = matrixData[8];
  const sy = Math.hypot(r00, r10);
  if (sy < 1e-6) return 0;
  return (Math.atan2(-r20, sy) * 180) / Math.PI;
}

function classifyHand(lm) {
  const handScale = dist(lm[0], lm[9]) || 1e-6;
  const indexExt = fingerExtended(lm, 5, 6, 8);
  const middleExt = fingerExtended(lm, 9, 10, 12);
  const ringExt = fingerExtended(lm, 13, 14, 16);
  const pinkyExt = fingerExtended(lm, 17, 18, 20);
  const thumbExt = angleDeg(vec(lm[1], lm[2]), vec(lm[2], lm[4])) < 35;

  if (indexExt && pinkyExt && !middleExt && !ringExt) return "rockstar";
  if (indexExt && !middleExt && !ringExt && !pinkyExt) return "oneFingerUp";
  if (!indexExt && !middleExt && !ringExt && !pinkyExt && !thumbExt) return "fist";
  if (indexExt && middleExt && ringExt && pinkyExt) {
    const palmUp = lm[0].y > lm[9].y && dist(lm[4], lm[17]) / handScale > 0.6;
    if (palmUp) return "handStretchedOut";
  }
  return null;
}

function classifyFrame(handRes, faceRes, now) {
  lastFaceSeenThisFrame = false;

  if (faceRes?.faceLandmarks?.length > 0) {
    const flm = faceRes.faceLandmarks[0];
    const mouthCenter = {
      x: (flm[13].x + flm[14].x) / 2,
      y: (flm[13].y + flm[14].y) / 2,
      z: ((flm[13].z || 0) + (flm[14].z || 0)) / 2,
    };
    const faceWidth = Math.hypot(flm[234].x - flm[454].x, flm[234].y - flm[454].y) || 0.2;
    const mouthOpen = Math.hypot(flm[13].x - flm[14].x, flm[13].y - flm[14].y) / faceWidth;
    const yawDeg = faceRes.facialTransformationMatrixes?.[0]?.data
      ? yawFromTransformMatrix(faceRes.facialTransformationMatrixes[0].data)
      : 0;
    lastYawDebug = yawDeg;
    lastFace = { mouthCenter, faceWidth, mouthOpen, yawDeg, t: now };
    lastFaceSeenThisFrame = true;
  }

  const hands = handRes?.landmarks || [];
  const faceFresh = lastFace && now - lastFace.t < FACE_STALE_MS;

  if (hands.length === 2) {
    const dIndex = dist(hands[0][8], hands[1][8]);
    if (dIndex < 0.08) return "twoFingersTogether";
    if (faceFresh && hands[0][0].y < lastFace.mouthCenter.y && hands[1][0].y < lastFace.mouthCenter.y) {
      return "twoHandsOnHead";
    }
  }

  if (hands.length >= 1 && faceFresh) {
    const threshold = lastFaceSeenThisFrame
      ? HAND_COVER_FACE_DIST_FACE_SEEN
      : HAND_COVER_FACE_DIST_FACE_LOST;
    for (const lm of hands) {
      if (classifyHand(lm) === "oneFingerUp") {
        const tipDist = Math.hypot(lm[8].x - lastFace.mouthCenter.x, lm[8].y - lastFace.mouthCenter.y) / lastFace.faceWidth;
        if (tipDist < 1.15) return "shhh";
      }
      const palm = lm[9];
      const d = Math.hypot(palm.x - lastFace.mouthCenter.x, palm.y - lastFace.mouthCenter.y) / lastFace.faceWidth;
      if (d < threshold) {
        return lastFace.mouthOpen > 0.06 ? "crashOutCat" : "handCoverFace";
      }
    }
  }

  for (const lm of hands) {
    const g = classifyHand(lm);
    if (g) return g;
  }

  if (lastFaceSeenThisFrame && Math.abs(lastYawDebug) >= SIDE_EYE_YAW_DEG) {
    return "sideEyeCat";
  }

  return "default";
}

function loop() {
  if (!running) return;
  const now = performance.now();
  if (video.currentTime !== lastVideoTime && video.readyState >= 2) {
    lastVideoTime = video.currentTime;
    const handRes = handLandmarker.detectForVideo(video, now);
    const faceRes = faceLandmarker.detectForVideo(video, now);
    const detected = classifyFrame(handRes, faceRes, now);

    if (detected !== "default") lastNonDefaultAt = now;

    if (detected === candidateGesture) {
      candidateStreak++;
    } else {
      candidateGesture = detected;
      candidateStreak = 1;
    }

    if (candidateStreak >= STABLE_FRAMES_REQUIRED && candidateGesture !== currentGesture) {
      if (candidateGesture !== "default" || now - lastNonDefaultAt > DEFAULT_FALLBACK_MS) {
        setMeme(candidateGesture);
      }
    }

    debugHud.textContent = `gesture: ${currentGesture}\nyaw: ${lastYawDebug.toFixed(1)}°\nhands: ${handRes?.landmarks?.length || 0}`;
  }
  requestAnimationFrame(loop);
}

document.getElementById("start-cam-btn").addEventListener("click", async () => {
  try {
    debugHud.textContent = "loading MediaPipe...";
    const fileset = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );
    handLandmarker = await HandLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numHands: 2,
    });
    faceLandmarker = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      runningMode: "VIDEO",
      numFaces: 1,
      outputFacialTransformationMatrixes: true,
    });

    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    camPlaceholder.classList.add("hidden");
    running = true;
    requestAnimationFrame(loop);
  } catch (err) {
    debugHud.textContent = "camera blocked — use gesture pills above";
  }
});
