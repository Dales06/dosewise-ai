import {
  FilesetResolver,
  HandLandmarker,
  FaceLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video = document.getElementById("cam");
const status = document.getElementById("status");

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { facingMode: "user" },
  });
  video.srcObject = stream;
  await video.play();
}

async function loadAI() {
  const files = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm",
  );
  const handAI = await HandLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    },
    runningMode: "VIDEO",
    numHands: 1,
  });
  const faceAI = await FaceLandmarker.createFromOptions(files, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    },
    runningMode: "VIDEO",
    numFaces: 1,
  });
  return { handAI, faceAI };
}

function distance(a, b) {
  const dx = (a.x - b.x) * video.videoWidth;
  const dy = (a.y - b.y) * video.videoHeight;
  return Math.sqrt(dx * dx + dy * dy);
}

// ---------- Send a message to the mobile app (does nothing in a normal browser) ----------
function sendToApp(message) {
  if (window.ReactNativeWebView) {
    window.ReactNativeWebView.postMessage(JSON.stringify(message));
  }
}

// ---------- Settings (easy to tune) ----------
const NEAR_MOUTH = 0.4;  // how close the hand must be to the mouth
const BELOW_NOSE = 0.08; // the hand must be at least this far below the nose
const MOUTH_OPEN = 0.06; // how open the mouth must be
const COVER_MS = 200;    // face hidden this long by a hand = "mouth covered"
const TOO_FAR = 0.2;     // face smaller than this (share of screen width) = too far

// ---------- The "story" the guard follows ----------
const WINDOW_MS = 6000;
let stage = "WAITING";
let stageStart = 0;
let detectedUntil = 0;
let doseCount = 0;

// ---------- Memory for when the hand hides the face ----------
let lastMouth = null;
let lastFaceWidth = 0;
let faceLostSince = null;

// ---------- FPS counter ----------
let frames = 0;
let fps = 0;
let lastFpsTime = performance.now();

// ---------- Beep sound ----------
const audioCtx = new AudioContext();
document.addEventListener("click", () => audioCtx.resume());

function beep() {
  const osc = audioCtx.createOscillator();
  osc.frequency.value = 880;
  osc.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.25);
}

// ---------- The guard's rulebook ----------
function updateStage(now, nearMouth, mouthIsOpen) {
  if (stage === "WAITING" && nearMouth) {
    stage = "HAND_AT_MOUTH";
    stageStart = now;
  } else if (stage === "HAND_AT_MOUTH" && mouthIsOpen) {
    stage = "MOUTH_OPENED";
  } else if (stage === "MOUTH_OPENED" && !nearMouth) {
    detectedUntil = now + 3000;
    doseCount++;
    beep();
    sendToApp({ type: "dose", time: Date.now() });
    stage = "WAITING";
  }
}

// ---------- Find the hand point closest to a target ----------
function closestPoint(hand, target) {
  let best = null;
  let bestDist = Infinity;
  for (const p of hand) {
    const d = distance(p, target);
    if (d < bestDist) {
      bestDist = d;
      best = p;
    }
  }
  return { point: best, dist: bestDist };
}

function checkFrame(handAI, faceAI) {
  const now = performance.now();

  frames++;
  if (now - lastFpsTime > 1000) {
    fps = frames;
    frames = 0;
    lastFpsTime = now;
  }

  const hands = handAI.detectForVideo(video, now);
  const faces = faceAI.detectForVideo(video, now);

  const handSeen = hands.landmarks.length > 0;
  const faceSeen = faces.faceLandmarks.length > 0;

  let numbers = "I need to see your face";
  let warning = "";

  if (faceSeen) {
    faceLostSince = null;
    const face = faces.faceLandmarks[0];
    const mouth = {
      x: (face[13].x + face[14].x) / 2,
      y: (face[13].y + face[14].y) / 2,
    };
    const faceWidth = distance(face[234], face[454]);

    lastMouth = mouth;
    lastFaceWidth = faceWidth;

    const faceSize = faceWidth / video.videoWidth;
    if (faceSize < TOO_FAR) warning = "⚠️ MOVE CLOSER TO THE CAMERA<br>";

    const mouthOpen = distance(face[13], face[14]) / faceWidth;
    const mouthIsOpen = mouthOpen > MOUTH_OPEN;

    if (handSeen) {
      const hand = hands.landmarks[0];

      const closest = closestPoint(hand, mouth);
      const mouthGap = closest.dist / faceWidth;

      const belowNoseBy =
        ((closest.point.y - face[1].y) * video.videoHeight) / faceWidth;

      const nearMouth = mouthGap < NEAR_MOUTH && belowNoseBy > BELOW_NOSE;
      updateStage(now, nearMouth, mouthIsOpen);

      numbers =
        "To mouth: " + mouthGap.toFixed(2) + "<br>" +
        "Below nose by: " + belowNoseBy.toFixed(2) + "<br>" +
        "Mouth open: " + mouthOpen.toFixed(2) + "<br>" +
        "Face size: " + faceSize.toFixed(2) + "<br>" +
        "Near mouth: " + nearMouth + "<br>" +
        "Mouth open enough: " + mouthIsOpen;
    } else {
      updateStage(now, false, false);
      numbers =
        "I see your face but no hand<br>" +
        "Mouth open: " + mouthOpen.toFixed(2) + "<br>" +
        "Face size: " + faceSize.toFixed(2);
    }
  } else {
    if (faceLostSince === null) faceLostSince = now;
    numbers = "I can't see your face";

    if (handSeen && stage !== "WAITING" && lastMouth) {
      const closest = closestPoint(hands.landmarks[0], lastMouth);
      const stillNear = closest.dist / lastFaceWidth < NEAR_MOUTH;

      if (stillNear && now - faceLostSince > COVER_MS) {
        updateStage(now, true, true);
        numbers = "Face hidden by your hand → counted as mouth covered";
      }
    }
  }

  if (stage !== "WAITING" && now - stageStart > WINDOW_MS) {
    stage = "WAITING";
  }

  // ---------- Loud feedback ----------
  const detected = now < detectedUntil;
  const verdict = detected ? "✅ DOSE DETECTED" : "Waiting...";

  document.body.style.background = detected ? "#16a34a" : "";
  status.style.fontSize = detected ? "32px" : "16px";
  status.style.fontWeight = detected ? "bold" : "normal";

  status.innerHTML =
    verdict +
    "<br>Doses detected: " + doseCount +
    "<br>Stage: " + stage +
    "<br>FPS: " + fps +
    "<br>" + warning + numbers;

  requestAnimationFrame(() => checkFrame(handAI, faceAI));
}

async function main() {
  try {
    await startCamera();
    status.textContent = "Loading AI... (needs internet)";
    const { handAI, faceAI } = await loadAI();
    checkFrame(handAI, faceAI);
  } catch (err) {
    status.textContent = "ERROR: " + err.message;
  }
}

main();