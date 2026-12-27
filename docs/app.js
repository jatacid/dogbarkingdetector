// Yield to the main thread without being throttled in background tabs.
// MessageChannel callbacks fire as macrotasks and are not subject to
// the 1-second minimum that browsers impose on setTimeout in hidden tabs.
function yieldToMain() {
    return new Promise(resolve => {
        const { port1, port2 } = new MessageChannel();
        port1.onmessage = resolve;
        port2.postMessage(null);
    });
}

let model;
let audioContext;
let microphone;
let processor;
let isRecording = false;
let isLoaded = false;
let isFileModelsLoaded = false;
let recordBtn;
let stopBtn;
let recStatus;
let recElapsed;
let recProgressBar;
let recProgressFill;
let recProgressText;
let waveformCanvas;
let waveformCtx;

let waveformAnimId;
let recordingStartTime = null;

let recordingTimerInterval = null;
let recordingElapsedOffset = 0; // accumulated seconds from previous segments
let analyserNode = null;
let animationId;
let detectionList;
let dogLogBody;
let totalRecordingsDisplay;
let logStartTimeDisplay;
let logEndTimeDisplay;
let logSessionStartDate = null;  // Date object: when user first started recording or file start time
let logSessionEndDate = null;    // Date object: time of last logged detection
let sensitivity = 0.3;

// Default secondary confirmation classes for ambiguous sounds (the 8 specific dog sounds)
const DEFAULT_CONFIRMATION_CLASSES = [69, 70, 71, 72, 73, 74, 75, 117];

// Default sound categories evaluated
const DEFAULT_CATEGORIES = [
    { index: 69, name: 'Dog', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 70, name: 'Bark', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 71, name: 'Yip', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 72, name: 'Howl', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 73, name: 'Bow-wow', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 74, name: 'Growling', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 75, name: 'Whimper', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 117, name: 'Canidae', default: 0.3, requiresConfirmation: false, confirmationClasses: [] },
    { index: 67, name: 'Animal', default: 0.3, requiresConfirmation: true, confirmationClasses: [...DEFAULT_CONFIRMATION_CLASSES] },
    { index: 68, name: 'Domestic animals', default: 0.3, requiresConfirmation: true, confirmationClasses: [...DEFAULT_CONFIRMATION_CLASSES] },
];

let activeCategories = JSON.parse(JSON.stringify(DEFAULT_CATEGORIES));
let categorySensitivity = {};
activeCategories.forEach(cat => { categorySensitivity[cat.index] = cat.default; });
let customCategories = []; // For backward compatibility
const DOG_CATEGORIES = DEFAULT_CATEGORIES;

// All 521 YAMNet class names
const ALL_YAMNET_CLASSES = [
    "Speech","Child speech, kid speaking","Conversation","Narration, monologue","Babbling",
    "Speech synthesizer","Shout","Bellow","Whoop","Yell","Children shouting","Screaming",
    "Whispering","Laughter","Baby laughter","Giggle","Snicker","Belly laugh","Chuckle, chortle",
    "Crying, sobbing","Baby cry, infant cry","Whimper","Wail, moan","Sigh","Singing","Choir",
    "Yodeling","Chant","Mantra","Child singing","Synthetic singing","Rapping","Humming","Groan",
    "Grunt","Whistling","Breathing","Wheeze","Snoring","Gasp","Pant","Snort","Cough",
    "Throat clearing","Sneeze","Sniff","Run","Shuffle","Walk, footsteps","Chewing, mastication",
    "Biting","Gargling","Stomach rumble","Burping, eructation","Hiccup","Fart","Hands",
    "Finger snapping","Clapping","Heart sounds, heartbeat","Heart murmur","Cheering","Applause",
    "Chatter","Crowd","Hubbub, speech noise, speech babble","Children playing","Animal",
    "Domestic animals, pets","Dog","Bark","Yip","Howl","Bow-wow","Growling","Whimper (dog)",
    "Cat","Purr","Meow","Hiss","Caterwaul","Livestock, farm animals, working animals","Horse",
    "Clip-clop","Neigh, whinny","Cattle, bovinae","Moo","Cowbell","Pig","Oink","Goat","Bleat",
    "Sheep","Fowl","Chicken, rooster","Cluck","Crowing, cock-a-doodle-doo","Turkey","Gobble",
    "Duck","Quack","Goose","Honk","Wild animals","Roaring cats (lions, tigers)","Roar","Bird",
    "Bird vocalization, bird call, bird song","Chirp, tweet","Squawk","Pigeon, dove","Coo","Crow",
    "Caw","Owl","Hoot","Bird flight, flapping wings","Canidae, dogs, wolves","Rodents, rats, mice",
    "Mouse","Patter","Insect","Cricket","Mosquito","Fly, housefly","Buzz","Bee, wasp, etc.",
    "Frog","Croak","Snake","Rattle","Whale vocalization","Music","Musical instrument",
    "Plucked string instrument","Guitar","Electric guitar","Bass guitar","Acoustic guitar",
    "Steel guitar, slide guitar","Tapping (guitar technique)","Strum","Banjo","Sitar","Mandolin",
    "Zither","Ukulele","Keyboard (musical)","Piano","Electric piano","Organ","Electronic organ",
    "Hammond organ","Synthesizer","Sampler","Harpsichord","Percussion","Drum kit","Drum machine",
    "Drum","Snare drum","Rimshot","Drum roll","Bass drum","Timpani","Tabla","Cymbal","Hi-hat",
    "Wood block","Tambourine","Rattle (instrument)","Maraca","Gong","Tubular bells",
    "Mallet percussion","Marimba, xylophone","Glockenspiel","Vibraphone","Steelpan","Orchestra",
    "Brass instrument","French horn","Trumpet","Trombone","Bowed string instrument",
    "String section","Violin, fiddle","Pizzicato","Cello","Double bass",
    "Wind instrument, woodwind instrument","Flute","Saxophone","Clarinet","Harp","Bell",
    "Church bell","Jingle bell","Bicycle bell","Tuning fork","Chime","Wind chime",
    "Change ringing (campanology)","Harmonica","Accordion","Bagpipes","Didgeridoo","Shofar",
    "Theremin","Singing bowl","Scratching (performance technique)","Pop music","Hip hop music",
    "Beatboxing","Rock music","Heavy metal","Punk rock","Grunge","Progressive rock",
    "Rock and roll","Psychedelic rock","Rhythm and blues","Soul music","Reggae","Country",
    "Swing music","Bluegrass","Funk","Folk music","Middle Eastern music","Jazz","Disco",
    "Classical music","Opera","Electronic music","House music","Techno","Dubstep","Drum and bass",
    "Electronica","Electronic dance music","Ambient music","Trance music","Music of Latin America",
    "Salsa music","Flamenco","Blues","Music for children","New-age music","Vocal music","A capella",
    "Music of Africa","Afrobeat","Christian music","Gospel music","Music of Asia","Carnatic music",
    "Music of Bollywood","Ska","Traditional music","Independent music","Song","Background music",
    "Theme music","Jingle (music)","Soundtrack music","Lullaby","Video game music","Christmas music",
    "Dance music","Wedding music","Happy music","Sad music","Tender music","Exciting music",
    "Angry music","Scary music","Wind","Rustling leaves","Wind noise (microphone)","Thunderstorm",
    "Thunder","Water","Rain","Raindrop","Rain on surface","Stream","Waterfall","Ocean",
    "Waves, surf","Steam","Gurgling","Fire","Crackle","Vehicle","Boat, Water vehicle",
    "Sailboat, sailing ship","Rowboat, canoe, kayak","Motorboat, speedboat","Ship",
    "Motor vehicle (road)","Car","Vehicle horn, car horn, honking","Toot","Car alarm",
    "Power windows, electric windows","Skidding","Tire squeal","Car passing by",
    "Race car, auto racing","Truck","Air brake","Air horn, truck horn","Reversing beeps",
    "Ice cream truck, ice cream van","Bus","Emergency vehicle","Police car (siren)",
    "Ambulance (siren)","Fire engine, fire truck (siren)","Motorcycle",
    "Traffic noise, roadway noise","Rail transport","Train","Train whistle","Train horn",
    "Railroad car, train wagon","Train wheels squealing","Subway, metro, underground","Aircraft",
    "Aircraft engine","Jet engine","Propeller, airscrew","Helicopter",
    "Fixed-wing aircraft, airplane","Bicycle","Skateboard","Engine",
    "Light engine (high frequency)","Dental drill, dentist's drill","Lawn mower","Chainsaw",
    "Medium engine (mid frequency)","Heavy engine (low frequency)","Engine knocking",
    "Engine starting","Idling","Accelerating, revving, vroom","Door","Doorbell","Ding-dong",
    "Sliding door","Slam","Knock","Tap","Squeak","Cupboard open or close",
    "Drawer open or close","Dishes, pots, and pans","Cutlery, silverware","Chopping (food)",
    "Frying (food)","Microwave oven","Blender","Water tap, faucet",
    "Sink (filling or washing)","Bathtub (filling or washing)","Hair dryer","Toilet flush",
    "Toothbrush","Electric toothbrush","Vacuum cleaner","Zipper (clothing)","Keys jangling",
    "Coin (dropping)","Scissors","Electric shaver, electric razor","Shuffling cards","Typing",
    "Typewriter","Computer keyboard","Writing","Alarm","Telephone","Telephone bell ringing",
    "Ringtone","Telephone dialing, DTMF","Dial tone","Busy signal","Alarm clock","Siren",
    "Civil defense siren","Buzzer","Smoke detector, smoke alarm","Fire alarm","Foghorn","Whistle",
    "Steam whistle","Mechanisms","Ratchet, pawl","Clock","Tick","Tick-tock","Gears","Pulleys",
    "Sewing machine","Mechanical fan","Air conditioning","Cash register","Printer","Camera",
    "Single-lens reflex camera","Tools","Hammer","Jackhammer","Sawing","Filing (rasp)","Sanding",
    "Power tool","Drill","Explosion","Gunshot, gunfire","Machine gun","Fusillade","Artillery fire",
    "Cap gun","Fireworks","Firecracker","Burst, pop","Eruption","Boom","Wood","Chop","Splinter",
    "Crack","Glass","Chink, clink","Shatter","Liquid","Splash, splatter","Slosh","Squish","Drip",
    "Pour","Trickle, dribble","Gush","Fill (with liquid)","Spray","Pump (liquid)","Stir",
    "Boiling","Sonar","Arrow","Whoosh, swoosh, swish","Thump, thud","Thunk","Electronic tuner",
    "Effects unit","Chorus effect","Basketball bounce","Bang","Slap, smack","Whack, thwack",
    "Smash, crash","Breaking","Bouncing","Whip","Flap","Scratch","Scrape","Rub","Roll","Crushing",
    "Crumpling, crinkling","Tearing","Beep, bleep","Ping","Ding","Clang","Squeal","Creak",
    "Rustle","Whir","Clatter","Sizzle","Clicking","Clickety-clack","Rumble","Plop",
    "Jingle, tinkle","Hum","Zing","Boing","Crunch","Silence","Sine wave","Harmonic","Chirp tone",
    "Sound effect","Pulse","Inside, small room","Inside, large room or hall","Inside, public space",
    "Outside, urban or manmade","Outside, rural or natural","Reverberation","Echo","Noise",
    "Environmental noise","Static","Mains hum","Distortion","Sidetone","Cacophony","White noise",
    "Pink noise","Throbbing","Vibration","Television","Radio","Field recording"
];
let lastDetectionTime = 0;
let lastLoggedDetectionTime = 0;
let mediaStream = null;
let saveAsHtmlBtn;
let saveAsCsvBtn;
let shareBtn;
let shareAppBtn;
let micHelpText;
let hasShared = false;
let lastShareUrl = '';
let audioTickCount = 0;
let wakeAudioSource = null;
let wakeLock = null;
let totalRecordings = 0;
let fileInput;
let fileListEl;
let processFileBtn;
let fileProgress;
let fileProgressFill;
let progressText;
let dropZone;
let cancelProcessBtn;
let fileStartTimeInput;
let clearStartTimeBtn;
let userModifiedStartTime = false;
let selectedFiles = [];
let isProcessingFile = false;
let isMicLoading = false;
let fileCurrentTime = 0; // Current time position in seconds during file processing
let fileTimeAccumulatedOffset = 0; // Accumulated duration of all previously processed files
let currentProcessingFileName = null; // Filename of the file currently being processed
let currentPlayingButton = null; // Track currently playing audio button
const WINDOW_SIZE = 15360; // 0.96s at 16kHz
const HOP_SIZE = 7680; // 0.48s at 16kHz
const SAVE_BUFFER_SIZE = 32000; // 2s at 16kHz for full bark capture
let windowBuffer = new Float32Array(WINDOW_SIZE);
let saveBuffer = new Float32Array(SAVE_BUFFER_SIZE);
let saveIndex = 0;
let bufferFilled = false;
let windowPosition = 0; // Track position in the window
let predictionBuffer = []; // Buffer to hold predictions over 0.96s period
let predictionCount = 0; // Counter for predictions in current period
let isYamnetBusy = false;  // Prevents concurrent YAMNet inference
let pendingYamnetWindow = null; // Latest window queued while inference was in progress

function updateProgressBar(btn, percentage) {
    const progressFill = btn.querySelector('.progress-fill');
    if (progressFill) {
        progressFill.style.width = percentage + '%';
    }
}

function formatLocalDateTime(date = new Date()) {
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const parts = new Intl.DateTimeFormat('en-US', {
        timeZone: tz,
        year: 'numeric', month: '2-digit', day: '2-digit',
        hour: '2-digit', minute: '2-digit', second: '2-digit',
        hourCycle: 'h23'
    }).formatToParts(date);
    const get = type => parts.find(p => p.type === type)?.value ?? '00';
    return `${get('year')}-${get('month')}-${get('day')}T${get('hour')}:${get('minute')}:${get('second')}`;
}

async function init() {
    recordBtn = document.getElementById('recordBtn');
    stopBtn = document.getElementById('stopBtn');
    recStatus = document.getElementById('recStatus');

    recElapsed = document.getElementById('recElapsed');
    recProgressBar = document.getElementById('recProgressBar');
    recProgressFill = document.getElementById('recProgressFill');
    recProgressText = document.getElementById('recProgressText');
    waveformCanvas = document.getElementById('waveformCanvas');
    waveformCtx = waveformCanvas.getContext('2d');

    detectionList = document.getElementById('detectionList');
    dogLogBody = document.getElementById('dogLogBody');
    totalRecordingsDisplay = document.getElementById('totalRecordings');
    logStartTimeDisplay = document.getElementById('logStartTime');
    logEndTimeDisplay = document.getElementById('logEndTime');
    saveAsHtmlBtn = document.getElementById('saveAsHtmlBtn');
    saveAsCsvBtn = document.getElementById('saveAsCsvBtn');
    shareBtn = document.getElementById('shareBtn');
    shareAppBtn = document.getElementById('shareAppBtn');
    micHelpText = document.getElementById('micHelpText');
    fileInput = document.getElementById('fileInput');
    fileListEl = document.getElementById('fileList');
    processFileBtn = document.getElementById('processFileBtn');
    fileProgress = document.getElementById('fileProgress');
    fileProgressFill = document.getElementById('fileProgressFill');
    progressText = document.getElementById('progressText');
    dropZone = document.getElementById('dropZone');
    cancelProcessBtn = document.getElementById('cancelProcessBtn');
    fileStartTimeInput = document.getElementById('fileStartTime');
    clearStartTimeBtn = document.getElementById('clearStartTime');

    recordBtn.addEventListener('click', toggleRecording);
    stopBtn.addEventListener('click', () => { if (isRecording) stopRecording(); });
    document.getElementById('resetBtn').addEventListener('click', resetAll);

    // Sensitivity settings modal
    initSensitivityModal();

    // Size waveform canvas
    resizeWaveformCanvas();
    window.addEventListener('resize', resizeWaveformCanvas);
    drawIdleWaveform();
    saveAsHtmlBtn.addEventListener('click', () => showDonationInterstitial(saveAsHtml));
    saveAsCsvBtn.addEventListener('click', () => showDonationInterstitial(saveAsCsv));
    shareBtn.addEventListener('click', () => showDonationInterstitial(handleShareClick));
    shareAppBtn.addEventListener('click', shareApp);
    fileInput.addEventListener('change', handleFileSelect);
    processFileBtn.addEventListener('click', processFile);
    cancelProcessBtn.addEventListener('click', cancelProcessing);
    if (fileStartTimeInput && !fileStartTimeInput.value) {
        fileStartTimeInput.value = formatLocalDateTime();
    }
    if (fileStartTimeInput) {
        fileStartTimeInput.addEventListener('input', () => { userModifiedStartTime = true; });
        fileStartTimeInput.addEventListener('change', () => { userModifiedStartTime = true; });
    }
    clearStartTimeBtn.addEventListener('click', () => {
        fileStartTimeInput.value = '';
        userModifiedStartTime = true;
    });

    // Upload modal toggle
    const uploadToggleBtn = document.getElementById('uploadToggleBtn');
    const uploadModal = document.getElementById('uploadModal');
    const uploadPanelClose = document.getElementById('uploadPanelClose');
    uploadToggleBtn.addEventListener('click', () => {
        if (!userModifiedStartTime && fileStartTimeInput) {
            fileStartTimeInput.value = formatLocalDateTime();
        }
        uploadModal.style.display = 'flex';
    });
    uploadPanelClose.addEventListener('click', () => {
        if (!isProcessingFile) uploadModal.style.display = 'none';
    });
    uploadModal.addEventListener('click', (e) => {
        if (e.target === uploadModal && !isProcessingFile) {
            uploadModal.style.display = 'none';
        }
    });

    // Drag and drop functionality
    dropZone.addEventListener('dragover', handleDragOver);
    dropZone.addEventListener('dragleave', handleDragLeave);
    dropZone.addEventListener('drop', handleDrop);

    // Add placeholder entries to dog log immediately
    addPlaceholderEntries();

    // Initialize detection list with placeholder values
    updateDetectionList([]);

    // Initialize total recordings display
    updateTotalRecordings();

    // Initialize modal event listeners
    initModalListeners();

    // Warn before closing the tab while recording or file processing is active
    window.addEventListener('beforeunload', (e) => {
        if (isRecording || isProcessingFile) {
            e.preventDefault();
        }
    });
}

async function loadModelsAndMic() {
    try {
        isMicLoading = true;
        recordBtn.disabled = true;
        recStatus.textContent = 'Initializing...';
        recStatus.className = 'rec-status loading';
        recProgressBar.style.display = 'flex';
        micHelpText.style.display = 'none';
        updateRecProgress(10, 'Initializing...');

        log('Initializing...');

        await tf.setBackend('wasm');
        await tf.ready();
        log('WASM backend ready');
        updateRecProgress(25, 'Setting up TensorFlow...');

        if (!model) {
            updateRecProgress(40, 'Loading YAMNet model...');
            model = await yamnet.load('./model/', {
                requestInit: { cache: 'no-cache' }
            });
            log('YAMNet model loaded');
        }
        updateRecProgress(60, 'Model loaded');

        updateRecProgress(70, 'Requesting microphone access...');
        micHelpText.style.display = 'block';
        const constraints = {
            audio: {
                echoCancellation: false,
                noiseSuppression: false,
                autoGainControl: true,
                channelCount: 1,
                sampleRate: { ideal: 16000 }
            }
        };

        mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
        log('Microphone ready');
        micHelpText.style.display = 'none';
        updateRecProgress(80, 'Setting up audio processing...');

        audioContext = new (window.AudioContext || window.webkitAudioContext)();
        window.audioContextInstance = audioContext;

        microphone = audioContext.createMediaStreamSource(mediaStream);

        // Create analyser for waveform visualization
        analyserNode = audioContext.createAnalyser();
        analyserNode.fftSize = 2048;
        microphone.connect(analyserNode);

        await audioContext.audioWorklet.addModule('audio-processor.js');
        processor = new AudioWorkletNode(audioContext, 'audio-processor');
        microphone.connect(processor);
        processor.connect(audioContext.destination);

        let audioBuffer = [];
        processor.port.onmessage = (event) => {
            if (event.data.type === 'audioData' && isRecording) {
                audioBuffer.push(...event.data.data);

                const sampleRate = audioContext.sampleRate;
                const chunkSize = Math.floor(sampleRate * 0.1);

                while (audioBuffer.length >= chunkSize) {
                    const chunk = audioBuffer.splice(0, chunkSize);
                    audioTickCount++;

                    const resampledChunk = resampleAudio(chunk, sampleRate, 16000);

                    processAudioChunk(resampledChunk, 16000);
                }
            }
        };

        updateRecProgress(90, 'Warming up model...');
        const testBuffer = new Float32Array(16000).fill(0);
        const warmupPredictions = await model.predict(testBuffer);
        warmupPredictions.dispose();

        isLoaded = true;
        isFileModelsLoaded = true;
        recordBtn.disabled = false;

        updateRecProgress(100, 'Ready');
        setTimeout(() => { recProgressBar.style.display = 'none'; }, 600);

        log('Ready to record');
        isMicLoading = false;

        await startRecording();

    } catch (error) {
        log(`ERROR: ${error.message}`);

        if (error.name === 'NotAllowedError' || error.name === 'PermissionDeniedError') {
            showToast('Microphone access denied. Please allow access and try again.');
        } else {
            showToast(`Error: ${error.message || error.toString()}`);
        }

        recordBtn.disabled = false;
        recStatus.textContent = 'Ready';
        recStatus.className = 'rec-status';
        recProgressBar.style.display = 'none';
        micHelpText.style.display = 'none';
        isMicLoading = false;
    }
}

function updateRecProgress(pct, text) {
    recProgressFill.style.width = pct + '%';
    recProgressText.textContent = text;
}

async function ensureFileModelsLoaded() {
    if (isFileModelsLoaded) return;

    const btn = processFileBtn;
    btn.disabled = true;
    btn.classList.add('loading');
    btn.querySelector('.button-text').textContent = 'Initializing...';
    updateProgressBar(btn, 10);

    log('Initializing file models...');

    await tf.setBackend('wasm');
    await tf.ready();
    log('WASM backend ready for files');
    btn.querySelector('.button-text').textContent = 'Setting up TensorFlow...';
    updateProgressBar(btn, 25);

    if (!model) {
        btn.querySelector('.button-text').textContent = 'Loading YAMNet model...';
        updateProgressBar(btn, 40);
        model = await yamnet.load('./model/', {
            requestInit: {
                cache: 'no-cache'
            }
        });
        log('YAMNet model loaded for files');
    }
    updateProgressBar(btn, 60);

    btn.querySelector('.button-text').textContent = 'Warming up model...';
    updateProgressBar(btn, 80);
    const testBuffer = new Float32Array(16000).fill(0);
    const warmupPredictions = await model.predict(testBuffer);
    warmupPredictions.dispose();

    isFileModelsLoaded = true;
    btn.classList.remove('loading');
    updateProgressBar(btn, 100);
    setTimeout(() => { updateProgressBar(btn, 0); }, 500);

    log('File models ready');
}

async function toggleRecording() {
    if (isMicLoading) return;
    if (isRecording) {
        stopRecording();
    } else if (!isLoaded) {
        // First time - load models and setup mic, then start recording
        await loadModelsAndMic();
    } else if (recordingElapsedOffset > 0) {
        // Resume from pause
        resumeRecording();
    } else {
        await startRecording();
    }
}

async function startRecording() {
    try {
        log('Recording started');

        // Show UI sections
        const dp = document.getElementById('detectionPlaceholder'); if (dp) dp.style.display = 'none';
        document.getElementById('dogLog').style.display = 'block';

        // Clear placeholder rows immediately when recording starts
        clearPlaceholders();

        // Enable recording
        isRecording = true;
        audioTickCount = 0;
        windowBuffer = new Float32Array(WINDOW_SIZE);
        saveBuffer = new Float32Array(SAVE_BUFFER_SIZE);
        saveIndex = 0;
        bufferFilled = false;
        windowPosition = 0;
        predictionBuffer = [];
        predictionCount = 0;
        isYamnetBusy = false;
        pendingYamnetWindow = null;

        // Disable file processing and upload during live recording
        processFileBtn.disabled = true;
        if (selectedFiles.length > 0) {
            processFileBtn.querySelector('.button-text').textContent = 'Recording in progress';
        }
        document.getElementById('uploadToggleBtn').disabled = true;
        document.getElementById('sensitivitySettingsBtn').disabled = true;

        // Request wake lock
        if ('wakeLock' in navigator) {
            try { wakeLock = await navigator.wakeLock.request('screen'); }
            catch (error) { startWakeAudio(); }
        } else {
            startWakeAudio();
        }

        // Update recorder UI
        recordBtn.classList.add('active');
        recordBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 16 16"><rect x="2" y="2" width="4" height="12" rx="1" fill="currentColor"/><rect x="10" y="2" width="4" height="12" rx="1" fill="currentColor"/></svg><span>Pause</span>';
        stopBtn.disabled = false;
        document.getElementById('resetBtn').disabled = false;
        recStatus.textContent = 'Recording';
        recStatus.className = 'rec-status recording';
        recElapsed.className = 'rec-elapsed active';


        // Set session start time if this is the first recording
        if (!logSessionStartDate) {
            logSessionStartDate = new Date();
            updateLogSessionTimes();
        }

        // Start timer (fresh start, reset offset)
        recordingElapsedOffset = 0;
        recordingStartTime = Date.now();
        recordingTimerInterval = setInterval(updateRecordingTimer, 1000);
        updateRecordingTimer();

        // Start waveform
        startWaveformAnimation();

    } catch (error) {
        log(`Recording error: ${error.message}`);
        showToast(`Error: ${error.message}`);
    }
}

function resumeRecording() {
    log('Recording resumed');

    isRecording = true;

    // Disable file processing and upload during live recording
    processFileBtn.disabled = true;
    if (selectedFiles.length > 0) {
        processFileBtn.querySelector('.button-text').textContent = 'Recording in progress';
    }
    document.getElementById('uploadToggleBtn').disabled = true;
    document.getElementById('sensitivitySettingsBtn').disabled = true;

    // Update recorder UI
    recordBtn.classList.add('active');
    recordBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 16 16"><rect x="2" y="2" width="4" height="12" rx="1" fill="currentColor"/><rect x="10" y="2" width="4" height="12" rx="1" fill="currentColor"/></svg><span>Pause</span>';
    stopBtn.disabled = false;
    recStatus.textContent = 'Recording';
    recStatus.className = 'rec-status recording';
    recElapsed.className = 'rec-elapsed active';

    // Resume timer from accumulated offset
    recordingStartTime = Date.now();
    recordingTimerInterval = setInterval(updateRecordingTimer, 1000);
    updateRecordingTimer();

    // Resume waveform
    startWaveformAnimation();

    // Re-acquire wake lock
    if ('wakeLock' in navigator) {
        navigator.wakeLock.request('screen').then(wl => { wakeLock = wl; }).catch(() => { startWakeAudio(); });
    } else {
        startWakeAudio();
    }
}

function stopRecording() {
    log('Recording paused');

    if (animationId) {
        cancelAnimationFrame(animationId);
        animationId = null;
    }

    isRecording = false;

    // Save accumulated elapsed time
    if (recordingStartTime) {
        recordingElapsedOffset += (Date.now() - recordingStartTime) / 1000;
        recordingStartTime = null;
    }

    // Update recorder UI
    recordBtn.classList.remove('active');
    recordBtn.innerHTML = '<svg width="16" height="16" viewBox="0 0 18 18"><circle cx="9" cy="9" r="8" fill="currentColor"/></svg><span>Record</span>';
    stopBtn.disabled = true;
    recStatus.textContent = 'Paused - press record to resume';
    recStatus.className = 'rec-status';
    recElapsed.className = 'rec-elapsed';

    // Stop timer
    if (recordingTimerInterval) {
        clearInterval(recordingTimerInterval);
        recordingTimerInterval = null;
    }

    // Stop waveform
    stopWaveformAnimation();

    // Keep sections visible
    const dp2 = document.getElementById('detectionPlaceholder'); if (dp2) dp2.style.display = 'block';

    // Release wake lock or stop silent audio loop
    if (wakeLock) {
        try { wakeLock.release(); wakeLock = null; }
        catch (error) { /* ignore */ }
    } else {
        stopWakeAudio();
    }

    // Re-enable file processing if files are selected
    if (selectedFiles.length > 0) {
        processFileBtn.disabled = false;
        processFileBtn.querySelector('.button-text').textContent = 'Start Processing';
    }

    // Re-enable upload and settings buttons
    document.getElementById('uploadToggleBtn').disabled = false;
    document.getElementById('sensitivitySettingsBtn').disabled = false;

    // Already logged above
}

function resetAll() {
    // Stop recording first if active
    if (isRecording) stopRecording();

    // Reset waveform canvas to idle state
    drawIdleWaveform();

    // Reset detection list to placeholder
    updateDetectionList([]);

    // Clear dog log table and re-add placeholder
    dogLogBody.innerHTML = '';
    totalRecordings = 0;
    updateTotalRecordings();
    addPlaceholderEntries();

    // Reset timer display
    recordingElapsedOffset = 0;
    recordingStartTime = null;
    recElapsed.textContent = '00:00:00';

    recStatus.textContent = 'Ready - press record to start';
    recStatus.className = 'rec-status';

    // Reset detection timing
    lastDetectionTime = 0;
    lastLoggedDetectionTime = 0;

    // Reset session start/end times
    logSessionStartDate = null;
    logSessionEndDate = null;
    updateLogSessionTimes();

    // Reset share state
    hasShared = false;
    lastShareUrl = '';

    // Reset file start time
    userModifiedStartTime = false;
    if (fileStartTimeInput) {
        fileStartTimeInput.value = formatLocalDateTime();
    }

    // Release microphone and audio context to remove browser recording indicator
    if (mediaStream) {
        mediaStream.getTracks().forEach(track => track.stop());
        mediaStream = null;
    }
    if (processor) {
        processor.disconnect();
        processor = null;
    }
    if (microphone) {
        microphone.disconnect();
        microphone = null;
    }
    if (audioContext) {
        audioContext.close();
        audioContext = null;
        window.audioContextInstance = null;
    }
    isLoaded = false;

    // Disable reset button (nothing to reset)
    document.getElementById('resetBtn').disabled = true;

    log('Reset complete');
}

function processAudioChunk(audioData, sampleRate) {
    try {
        // Process audio data and fill both buffers simultaneously
        for (let i = 0; i < audioData.length; i++) {
            // Add to save buffer first (for bark capture)
            saveBuffer[saveIndex] = audioData[i];
            saveIndex = (saveIndex + 1) % SAVE_BUFFER_SIZE;
            if (saveIndex === 0) bufferFilled = true;

            // Add to window buffer for YAMNet processing
            if (windowPosition < WINDOW_SIZE) {
                windowBuffer[windowPosition] = audioData[i];
                windowPosition++;
            } else {
                // Window is full, shift by hop size and add new data
                windowBuffer.copyWithin(0, HOP_SIZE);
                windowPosition = WINDOW_SIZE - HOP_SIZE;
                windowBuffer[windowPosition] = audioData[i];
                windowPosition++;

                // Only process every full window (every 0.96s), not every hop
                // This ensures we process once per complete window, not every 0.48s
                processYamnetWindow(windowBuffer.slice());
                predictionCount++;
            }
        }

    } catch (error) {
        log(`ERROR Processing chunk: ${error.message}`);
    }
}

function resampleAudio(audioData, fromRate, toRate) {
    const ratio = toRate / fromRate;
    const newLength = Math.floor(audioData.length * ratio);
    const resampled = new Float32Array(newLength);

    for (let i = 0; i < newLength; i++) {
        const index = i / ratio;
        const low = Math.floor(index);
        const high = Math.min(low + 1, audioData.length - 1);
        const weight = index - low;
        resampled[i] = audioData[low] * (1 - weight) + audioData[high] * weight;
    }

    return resampled;
}

function processYamnetWindow(yamnetInput) {
    if (isYamnetBusy) {
        // Drop the previous pending window and queue the latest one
        pendingYamnetWindow = yamnetInput;
        return;
    }
    isYamnetBusy = true;
    _runYamnetInference(yamnetInput).finally(() => {
        isYamnetBusy = false;
        if (pendingYamnetWindow !== null) {
            const next = pendingYamnetWindow;
            pendingYamnetWindow = null;
            processYamnetWindow(next);
        }
    });
}

async function _runYamnetInference(yamnetInput) {
    let yamnetTensor = null;
    let predictions = null;
    try {
        // Amplitude normalization (remove DC offset and normalize)
        const len = yamnetInput.length;
        let mean = 0;
        for (let i = 0; i < len; i++) mean += yamnetInput[i];
        mean /= len;

        const normalized = new Float32Array(len);
        let maxAbs = 0;
        for (let i = 0; i < len; i++) {
            normalized[i] = yamnetInput[i] - mean;
            if (Math.abs(normalized[i]) > maxAbs) maxAbs = Math.abs(normalized[i]);
        }
        if (maxAbs > 0) {
            for (let i = 0; i < len; i++) normalized[i] /= maxAbs;
        }

        // Run YAMNet inference
        yamnetTensor = tf.tensor(normalized, [WINDOW_SIZE], 'float32');
        predictions = await model.predict(yamnetTensor);
        const scores = await predictions.data();

        // Store predictions in buffer
        predictionBuffer.push(scores);

        // Check if we have 2 predictions (0.96s worth: 0.48s hop * 2 = 0.96s)
        if (predictionBuffer.length >= 2) {
            // Combine predictions by averaging
            const combinedScores = new Float32Array(scores.length);
            for (let i = 0; i < scores.length; i++) {
                combinedScores[i] = predictionBuffer.reduce((sum, pred) => sum + pred[i], 0) / predictionBuffer.length;
            }

            // Get top 5 classes for display from combined scores
            const topClasses = [];
            for (let i = 0; i < Math.min(combinedScores.length, 521); i++) {
                topClasses.push({
                    index: i,
                    score: combinedScores[i],
                    name: model.classNames[i] || `Class ${i}`
                });
            }
            topClasses.sort((a, b) => b.score - a.score);

            // Update UI with top detections
            updateDetectionList(topClasses);

            // Log all YAMNet predictions for debugging
            const allPredictions = Array.from(combinedScores)
                .map((score, index) => ({ score, index }))
                .filter(item => item.score > 0.01)
                .sort((a, b) => b.score - a.score)
                .slice(0, 10) // Top 10 predictions
                .map(item => `${model.classNames[item.index]} (${(item.score * 100).toFixed(1)}%)`)
                .join(', ');
            log(`YAMNet: ${allPredictions}`);

            // Helper to get class name
            const getClassName = (idx) => {
                if (model && model.classNames && model.classNames[idx]) return model.classNames[idx];
                return ALL_YAMNET_CLASSES[idx] || `Class ${idx}`;
            };

            // Evaluate detection across active categories
            const qualifyingDetections = [];
            for (const cat of activeCategories) {
                const score = combinedScores[cat.index] || 0;
                const threshold = getSensitivity(cat.index);
                if (score > threshold) {
                    if (cat.requiresConfirmation && cat.confirmationClasses && cat.confirmationClasses.length > 0) {
                        const minConfScore = cat.confirmationThreshold !== undefined ? cat.confirmationThreshold : 0.01;
                        const hasConfirmation = cat.confirmationClasses.some(confIdx => (combinedScores[confIdx] || 0) > minConfScore);
                        if (hasConfirmation) {
                            qualifyingDetections.push({ cat, score, name: getClassName(cat.index) });
                        }
                    } else {
                        // Direct trigger
                        qualifyingDetections.push({ cat, score, name: getClassName(cat.index) });
                    }
                }
            }

            const shouldDetectDog = qualifyingDetections.length > 0;

            if (shouldDetectDog) {
                const currentTime = isProcessingFile ? fileCurrentTime : (Date.now() / 1000); // Use file time or real time
                const timeSinceLastLog = currentTime - lastLoggedDetectionTime;
                const COOLDOWN_SECONDS = 4.0;

                // Collect all monitored classes above 1% threshold for display in log
                const monitoredIndices = new Set();
                activeCategories.forEach(c => {
                    monitoredIndices.add(c.index);
                    if (c.confirmationClasses) {
                        c.confirmationClasses.forEach(idx => monitoredIndices.add(idx));
                    }
                });

                let relevantClasses = Array.from(monitoredIndices)
                    .filter(classIdx => (combinedScores[classIdx] || 0) > 0.01)
                    .map(classIdx => ({
                        name: getClassName(classIdx),
                        score: combinedScores[classIdx] || 0
                    }))
                    .sort((a, b) => b.score - a.score);

                if (relevantClasses.length === 0) {
                    relevantClasses = qualifyingDetections.map(q => ({ name: q.name, score: q.score }));
                }

                const soundList = relevantClasses.map(item => `${item.name} (${(item.score * 100).toFixed(1)}%)`).join(', ');

                // For file processing, no cooldown - log every detection
                if (isProcessingFile || timeSinceLastLog >= COOLDOWN_SECONDS) {
                    // Log to console and add to dog log
                    log(`Detection: ${soundList}`);
                    if (!isProcessingFile) {
                        showToast('Detection logged!');
                    }

                    // Temporarily update the page title to 'Captured!' (only for live recording)
                    if (!isProcessingFile) {
                        const originalTitle = document.title;
                        document.title = 'Captured!';
                        // Revert title after toast duration (1.5 seconds)
                        setTimeout(() => {
                            document.title = originalTitle;
                        }, 1500);
                    }

                    // Capture full 2-second buffer around detection
                    const capturedAudio = new Float32Array(SAVE_BUFFER_SIZE);
                    if (bufferFilled) {
                        // Buffer has wrapped around - get the most recent 2 seconds
                        const startIdx = saveIndex;
                        for (let i = 0; i < SAVE_BUFFER_SIZE; i++) {
                            capturedAudio[i] = saveBuffer[(startIdx + i) % SAVE_BUFFER_SIZE];
                        }
                    } else {
                        // Buffer hasn't wrapped yet - pad with zeros if needed
                        capturedAudio.set(saveBuffer.slice(0, saveIndex));
                        // Pad the rest with zeros to make it 2 seconds
                        for (let i = saveIndex; i < SAVE_BUFFER_SIZE; i++) {
                            capturedAudio[i] = 0;
                        }
                    }


                    // Create timestamp string and detection date
                    let timestamp;
                    let detectionDate = null;
                    if (isProcessingFile) {
                        const anchorValue = fileStartTimeInput ? fileStartTimeInput.value : '';
                        const totalElapsed = fileTimeAccumulatedOffset + fileCurrentTime;
                        if (anchorValue) {
                            // Anchor time set: compute absolute time = anchor + accumulated offset + position in current file
                            const anchorDate = new Date(anchorValue);
                            detectionDate = new Date(anchorDate.getTime() + totalElapsed * 1000);
                            timestamp = detectionDate.toLocaleTimeString();
                        } else {
                            // No anchor: show total elapsed position as MM:SS
                            const minutes = Math.floor(totalElapsed / 60);
                            const seconds = Math.floor(totalElapsed % 60);
                            timestamp = `${minutes.toString().padStart(2, '0')}:${seconds.toString().padStart(2, '0')} (file)`;
                        }
                    } else {
                        timestamp = new Date().toLocaleTimeString();
                    }

                    addToDogLog(timestamp, soundList, '', capturedAudio, 16000, detectionDate, currentProcessingFileName);
                    lastLoggedDetectionTime = currentTime;

                    // Mark this position on the waveform spectrogram
                    if (!isProcessingFile && spectroBuffer) {
                        detectionMarkers.push(spectroWriteHead);
                    }
                } else {
                    // Log to console with cooldown message, but don't add to dog log
                    log(`Detection Within ${COOLDOWN_SECONDS} Second Cooldown: ${soundList}`);
                }
            }

            // Clear buffer for next 0.96s period
            predictionBuffer = [];
        }

    } catch (error) {
        log(`ERROR Processing YAMNet: ${error.message}`);
    } finally {
        if (yamnetTensor) yamnetTensor.dispose();
        if (predictions) predictions.dispose();
    }
}


function getSensitivity(classIdx) {
    return categorySensitivity[classIdx] !== undefined ? categorySensitivity[classIdx] : sensitivity;
}

// Slider display helpers: slider goes 0.05–1.0 where higher = more sensitive
// Internally, threshold = 1.05 - sliderValue (so slider right = low threshold = more sensitive)
const DEFAULT_SLIDER_VALUE = 0.75; // maps to threshold 0.3
function thresholdToSlider(t) { return Math.round((1.05 - t) * 100) / 100; }
function sliderToThreshold(s) { return Math.round((1.05 - s) * 100) / 100; }
function sliderToDisplay(s) { return Math.round(s * 100) + '%'; }

function getActiveCategories() {
    return activeCategories;
}

function initSensitivityModal() {
    const btn = document.getElementById('sensitivitySettingsBtn');
    const uploadSensitivityBtn = document.getElementById('uploadSensitivityBtn');
    const modal = document.getElementById('sensitivityModal');
    const closeBtn = document.getElementById('sensitivityModalClose');
    const doneBtn = document.getElementById('sensitivityModalDone');
    const resetAllBtn = document.getElementById('resetAllSensitivity');
    const slidersContainer = document.getElementById('sensitivitySliders');

    // Build sliders for all active categories
    function buildSliders() {
        slidersContainer.innerHTML = '';

        if (activeCategories.length === 0) {
            const emptyEl = document.createElement('div');
            emptyEl.style.padding = '24px 12px';
            emptyEl.style.textAlign = 'center';
            emptyEl.style.color = '#64748b';
            emptyEl.innerHTML = '<p style="margin:0 0 14px 0;">No sound categories active.</p>';

            const addRow = document.createElement('div');
            addRow.className = 'add-category-row';
            addRow.innerHTML = `
                <button type="button" class="add-category-btn">
                    <span class="plus-icon">+</span> Add other categories
                </button>
            `;
            addRow.querySelector('.add-category-btn').addEventListener('click', () => {
                openCategoryBrowser(buildSliders);
            });
            emptyEl.appendChild(addRow);
            slidersContainer.appendChild(emptyEl);
            return;
        }

        activeCategories.forEach((cat, index) => {
            if (categorySensitivity[cat.index] === undefined) {
                categorySensitivity[cat.index] = cat.default !== undefined ? cat.default : 0.3;
            }

            // Small "OR" line break between each category
            if (index > 0) {
                const orDivider = document.createElement('div');
                orDivider.className = 'sensitivity-or-divider';
                orDivider.innerHTML = '<span>OR</span>';
                slidersContainer.appendChild(orDivider);
            }

            const card = document.createElement('div');
            const isConfChecked = !!cat.requiresConfirmation;
            card.className = 'sensitivity-card' + (isConfChecked ? ' has-confirmation' : '');

            const sliderVal = thresholdToSlider(categorySensitivity[cat.index]);

            card.innerHTML = `
                <div class="sensitivity-slider-row">
                    <div class="slider-label-group">
                        <span class="slider-label">${cat.name}</span>
                        <span class="cat-index-badge">#${cat.index}</span>
                    </div>
                    <input type="range" min="0.05" max="1.0" step="0.05" value="${sliderVal}" data-cat-index="${cat.index}">
                    <span class="slider-value">${sliderToDisplay(sliderVal)}</span>
                    <div class="slider-actions">
                        <button class="slider-reset-btn" title="Reset sensitivity to default" data-cat-index="${cat.index}">↺</button>
                        <button class="slider-reset-btn slider-remove-btn" title="Remove category" data-cat-index="${cat.index}">×</button>
                    </div>
                </div>
                <div class="confirmation-section">
                    <label class="confirmation-toggle-label">
                        <input type="checkbox" class="confirmation-toggle-checkbox" ${isConfChecked ? 'checked' : ''}>
                        <span>Require secondary confirmation sound</span>
                    </label>
                    <div class="confirmation-body" style="display: ${isConfChecked ? 'block' : 'none'};">
                        <div class="confirmation-hint">Trigger only if <strong>ANY</strong> of these secondary sounds are also heard (≥ 1%):</div>
                        <div class="confirmation-chips-wrapper">
                            <div class="confirmation-chips-list"></div>
                            <select class="confirmation-add-select" title="Add another confirmation sound">
                                <option value="">+ Add confirmation sound...</option>
                            </select>
                        </div>
                    </div>
                </div>
            `;

            // Slider input handling
            const slider = card.querySelector('input[type="range"]');
            const valueDisplay = card.querySelector('.slider-value');
            slider.addEventListener('input', () => {
                const val = parseFloat(slider.value);
                const thresh = sliderToThreshold(val);
                categorySensitivity[cat.index] = thresh;
                cat.default = thresh;
                valueDisplay.textContent = sliderToDisplay(val);
            });

            // Reset sensitivity button
            const resetBtn = card.querySelector('.slider-reset-btn');
            resetBtn.addEventListener('click', () => {
                const defaultDef = DEFAULT_CATEGORIES.find(d => d.index === cat.index);
                const defThreshold = defaultDef ? defaultDef.default : 0.3;
                categorySensitivity[cat.index] = defThreshold;
                cat.default = defThreshold;
                const defSlider = thresholdToSlider(defThreshold);
                slider.value = defSlider;
                valueDisplay.textContent = sliderToDisplay(defSlider);
            });

            // Remove button (supported for all categories)
            const removeBtn = card.querySelector('.slider-remove-btn');
            removeBtn.addEventListener('click', () => {
                activeCategories = activeCategories.filter(c => c.index !== cat.index);
                delete categorySensitivity[cat.index];
                buildSliders();
            });

            // Secondary confirmation toggle & chips
            const confCheckbox = card.querySelector('.confirmation-toggle-checkbox');
            const confBody = card.querySelector('.confirmation-body');
            const chipsList = card.querySelector('.confirmation-chips-list');
            const addSelect = card.querySelector('.confirmation-add-select');

            function renderChips() {
                chipsList.innerHTML = '';
                if (!cat.confirmationClasses || cat.confirmationClasses.length === 0) {
                    const emptyNotice = document.createElement('span');
                    emptyNotice.className = 'confirmation-empty-notice';
                    emptyNotice.textContent = 'No secondary sounds selected (acts as direct trigger until sounds are added).';
                    chipsList.appendChild(emptyNotice);
                } else {
                    cat.confirmationClasses.forEach(confIdx => {
                        const chip = document.createElement('span');
                        chip.className = 'confirmation-chip';
                        const soundName = ALL_YAMNET_CLASSES[confIdx] || `Class ${confIdx}`;
                        chip.innerHTML = `<span>${soundName}</span><button type="button" class="chip-remove-btn" title="Remove sound">×</button>`;
                        chip.querySelector('.chip-remove-btn').addEventListener('click', (e) => {
                            e.stopPropagation();
                            cat.confirmationClasses = cat.confirmationClasses.filter(idx => idx !== confIdx);
                            renderChips();
                            populateAddSelect();
                        });
                        chipsList.appendChild(chip);
                    });
                }
            }

            function populateAddSelect() {
                addSelect.innerHTML = '<option value="">+ Add confirmation sound...</option>';
                const existing = new Set(cat.confirmationClasses || []);
                existing.add(cat.index); // Do not let sound confirm itself

                // Group 1: Dog & Animal sounds
                const dogGroup = document.createElement('optgroup');
                dogGroup.label = 'Dog & Animal Sounds';
                const dogIndices = [69, 70, 71, 72, 73, 74, 75, 117, 67, 68].filter(idx => !existing.has(idx));
                dogIndices.forEach(idx => {
                    const opt = document.createElement('option');
                    opt.value = idx;
                    opt.textContent = ALL_YAMNET_CLASSES[idx] || `Class ${idx}`;
                    dogGroup.appendChild(opt);
                });
                if (dogIndices.length > 0) addSelect.appendChild(dogGroup);

                // Group 2: All other sound classes
                const otherGroup = document.createElement('optgroup');
                otherGroup.label = 'All Sound Classes';
                ALL_YAMNET_CLASSES.forEach((name, idx) => {
                    if (!existing.has(idx) && !dogIndices.includes(idx)) {
                        const opt = document.createElement('option');
                        opt.value = idx;
                        opt.textContent = `${name} (#${idx})`;
                        otherGroup.appendChild(opt);
                    }
                });
                addSelect.appendChild(otherGroup);
            }

            confCheckbox.addEventListener('change', () => {
                cat.requiresConfirmation = confCheckbox.checked;
                card.classList.toggle('has-confirmation', cat.requiresConfirmation);
                confBody.style.display = cat.requiresConfirmation ? 'block' : 'none';
                if (cat.requiresConfirmation && (!cat.confirmationClasses || cat.confirmationClasses.length === 0)) {
                    // Pre-fill with default dog sounds if empty
                    cat.confirmationClasses = [...DEFAULT_CONFIRMATION_CLASSES].filter(idx => idx !== cat.index);
                    renderChips();
                    populateAddSelect();
                }
            });

            addSelect.addEventListener('change', () => {
                const val = parseInt(addSelect.value, 10);
                if (!isNaN(val)) {
                    if (!cat.confirmationClasses) cat.confirmationClasses = [];
                    if (!cat.confirmationClasses.includes(val)) {
                        cat.confirmationClasses.push(val);
                        renderChips();
                        populateAddSelect();
                    }
                }
                addSelect.value = '';
            });

            renderChips();
            populateAddSelect();

            slidersContainer.appendChild(card);
        });

        // Small OR line break before the "Add other categories" button
        if (activeCategories.length > 0) {
            const orDivider = document.createElement('div');
            orDivider.className = 'sensitivity-or-divider';
            orDivider.innerHTML = '<span>OR</span>';
            slidersContainer.appendChild(orDivider);
        }

        // "Add other categories" button styled like the OR chain
        const addRow = document.createElement('div');
        addRow.className = 'add-category-row';
        addRow.innerHTML = `
            <button type="button" class="add-category-btn" id="addOtherCategoriesBtn">
                <span class="plus-icon">+</span> Add other categories
            </button>
        `;
        addRow.querySelector('.add-category-btn').addEventListener('click', () => {
            openCategoryBrowser(buildSliders);
        });
        slidersContainer.appendChild(addRow);
    }

    function openSensitivityModal() {
        buildSliders();
        modal.style.display = 'flex';
    }

    if (btn) btn.addEventListener('click', openSensitivityModal);
    if (uploadSensitivityBtn) uploadSensitivityBtn.addEventListener('click', openSensitivityModal);

    closeBtn.addEventListener('click', () => { if (!isProcessingFile) modal.style.display = 'none'; });
    doneBtn.addEventListener('click', () => { if (!isProcessingFile) modal.style.display = 'none'; });
    modal.addEventListener('click', (e) => { if (e.target === modal && !isProcessingFile) modal.style.display = 'none'; });

    resetAllBtn.addEventListener('click', () => {
        activeCategories = JSON.parse(JSON.stringify(DEFAULT_CATEGORIES));
        categorySensitivity = {};
        activeCategories.forEach(cat => { categorySensitivity[cat.index] = cat.default; });
        buildSliders();
    });
}

function openCategoryBrowser(onDoneCallback) {
    const browserModal = document.getElementById('categoryBrowserModal');
    const closeBtn = document.getElementById('categoryBrowserClose');
    const doneBtn = document.getElementById('categoryBrowserDone');
    const searchInput = document.getElementById('categorySearch');
    const listContainer = document.getElementById('categoryList');
    const countDisplay = document.getElementById('categoryCount');

    // All 521 class names from the model (loaded at runtime) or use static list
    const allClassNames = ALL_YAMNET_CLASSES;

    function renderList(filter) {
        listContainer.innerHTML = '';
        const lowerFilter = (filter || '').toLowerCase();
        let shown = 0;
        const activeIndices = new Set(activeCategories.map(c => c.index));

        allClassNames.forEach((name, index) => {
            if (lowerFilter && !name.toLowerCase().includes(lowerFilter) && !String(index).includes(lowerFilter)) return;
            shown++;
            const item = document.createElement('div');
            const isActive = activeIndices.has(index);
            item.className = 'category-list-item' + (isActive ? ' checked' : '');
            const isDefault = DEFAULT_CATEGORIES.some(d => d.index === index);
            item.innerHTML = `
                <input type="checkbox" ${isActive ? 'checked' : ''} data-index="${index}">
                <span class="cat-index">#${index}</span>
                <span class="cat-name">${name}${isDefault ? ' <em style="color:#888;font-size:11px;">(default)</em>' : ''}</span>
            `;
            const checkbox = item.querySelector('input[type="checkbox"]');
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) {
                    const defaultDef = DEFAULT_CATEGORIES.find(d => d.index === index);
                    if (defaultDef) {
                        activeCategories.push(JSON.parse(JSON.stringify(defaultDef)));
                        categorySensitivity[index] = defaultDef.default;
                    } else {
                        activeCategories.push({
                            index,
                            name,
                            default: 0.3,
                            requiresConfirmation: false,
                            confirmationClasses: []
                        });
                        categorySensitivity[index] = 0.3;
                    }
                    activeIndices.add(index);
                    item.classList.add('checked');
                } else {
                    activeCategories = activeCategories.filter(c => c.index !== index);
                    delete categorySensitivity[index];
                    activeIndices.delete(index);
                    item.classList.remove('checked');
                }
                countDisplay.textContent = `${activeCategories.length} categories active · ${shown} shown`;
            });
            item.addEventListener('click', (e) => {
                if (e.target !== checkbox) {
                    checkbox.checked = !checkbox.checked;
                    checkbox.dispatchEvent(new Event('change'));
                }
            });
            listContainer.appendChild(item);
        });
        countDisplay.textContent = `${activeCategories.length} categories active · ${shown} shown`;
    }

    searchInput.value = '';
    renderList('');

    searchInput.addEventListener('input', () => { renderList(searchInput.value); });

    function closeBrowser() {
        browserModal.style.display = 'none';
        if (onDoneCallback) onDoneCallback();
    }

    closeBtn.onclick = () => { if (!isProcessingFile) closeBrowser(); };
    doneBtn.onclick = () => { if (!isProcessingFile) closeBrowser(); };
    browserModal.onclick = (e) => { if (e.target === browserModal && !isProcessingFile) closeBrowser(); };

    browserModal.style.display = 'flex';
}

function updateTotalRecordings() {
    totalRecordingsDisplay.textContent = `Total Recordings = ${totalRecordings}`;
}

function formatLogTime(date) {
    if (!date) return '—';
    const hours = date.getHours();
    const minutes = date.getMinutes().toString().padStart(2, '0');
    const seconds = date.getSeconds().toString().padStart(2, '0');
    const ampm = hours >= 12 ? 'pm' : 'am';
    const displayHours = hours % 12 || 12;
    const day = date.getDate();
    const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    return `${day} ${monthNames[date.getMonth()]} ${date.getFullYear()}, ${displayHours}:${minutes}:${seconds}${ampm}`;
}

function updateLogSessionTimes() {
    logStartTimeDisplay.textContent = `Start Time = ${formatLogTime(logSessionStartDate)}`;
    logEndTimeDisplay.textContent = `End Time = ${formatLogTime(logSessionEndDate)}`;
}

function updateDetectionList(topClasses) {
    detectionList.innerHTML = '';

    // If not recording, show placeholder values
    if (!isRecording) {
        const placeholderClasses = [
            { name: 'Dog', score: 0.55 },
            { name: 'Birds', score: 0.10 },
            { name: 'Animal', score: 0.05 },
            { name: 'Typing', score: 0.045 },
            { name: 'Wind', score: 0.03 }
        ];
        placeholderClasses.forEach((classInfo, index) => {
            const detectionItem = document.createElement('div');
            detectionItem.className = 'detection-item placeholder-item';
            const pct = (classInfo.score * 100).toFixed(1);
            detectionItem.innerHTML = `
                <div class="detection-bar" style="width:${pct}%"></div>
                <span class="class-name">${index + 1}. ${classInfo.name}</span>
                <span class="confidence">${pct}%</span>
            `;
            detectionList.appendChild(detectionItem);
        });
    } else {
        topClasses.slice(0, 5).forEach((classInfo, index) => {
            const detectionItem = document.createElement('div');
            detectionItem.className = 'detection-item';
            const pct = (classInfo.score * 100).toFixed(1);
            detectionItem.innerHTML = `
                <div class="detection-bar" style="width:${pct}%"></div>
                <span class="class-name">${index + 1}. ${classInfo.name}</span>
                <span class="confidence">${pct}%</span>
            `;
            detectionList.appendChild(detectionItem);
        });
    }

}

function addPlaceholderEntries() {
    const examples = [
        { ts: '17th Dec 2026, 1:11:34pm', sound: 'Dog (53.4%), Domestic animals, pets (52.8%), Animal (51.4%), Bow-wow (24.9%), Bark (20.6%), Yip (14.0%), Canidae, dogs, wolves (13.2%), Whimper (dog) (11.8%), Howl (2.4%), Growling (1.5%)' },
        { ts: '17th Dec 2026, 1:11:36pm', sound: 'Dog (67.3%), Domestic animals, pets (66.2%), Animal (63.2%), Bow-wow (49.6%), Yip (28.7%), Bark (21.3%), Whimper (dog) (17.0%), Canidae, dogs, wolves (7.2%)' },
        { ts: '17th Dec 2026, 1:11:37pm', sound: 'Animal (97.8%), Domestic animals, pets (93.2%), Dog (92.2%), Bark (46.3%), Bow-wow (42.6%), Canidae, dogs, wolves (31.0%), Yip (29.9%), Whimper (dog) (14.2%), Howl (4.8%), Growling (4.2%)' },
        { ts: '17th Dec 2026, 1:11:40pm', sound: 'Animal (49.7%), Domestic animals, pets (49.0%), Dog (48.5%), Bow-wow (29.3%), Yip (21.8%), Bark (13.7%), Whimper (dog) (12.1%), Canidae, dogs, wolves (9.7%)' },
    ];

    examples.forEach(ex => {
        const row = document.createElement('tr');
        row.className = 'placeholder-row';
        row.style.opacity = '0.4';

        const tsCell = document.createElement('td');
        tsCell.textContent = ex.ts;

        const soundCell = document.createElement('td');
        soundCell.textContent = ex.sound;

        const playCell = document.createElement('td');
        const playBtn = document.createElement('button');
        playBtn.innerHTML = '▶';
        playBtn.className = 'play-btn';
        playBtn.disabled = true;
        playCell.appendChild(playBtn);

        const deleteCell = document.createElement('td');
        const deleteBtn = document.createElement('button');
        deleteBtn.innerHTML = '×';
        deleteBtn.className = 'delete-btn';
        deleteBtn.disabled = true;
        deleteCell.appendChild(deleteBtn);

        row.appendChild(tsCell);
        row.appendChild(soundCell);
        row.appendChild(playCell);
        row.appendChild(deleteCell);
        dogLogBody.appendChild(row);
    });

    // Add stamp overlay to the dog log table wrapper
    const dogLogTable = document.getElementById('dogLogTable');
    dogLogTable.classList.add('placeholder-stamp-wrapper');

    // Hide stats bar when showing placeholders
    document.querySelector('.log-stats-bar').style.display = 'none';
}

function clearPlaceholders() {
    const placeholders = dogLogBody.querySelectorAll('.placeholder-row');
    placeholders.forEach(p => p.remove());
    const dogLogTable = document.getElementById('dogLogTable');
    dogLogTable.classList.remove('placeholder-stamp-wrapper');
    // Show stats bar again
    document.querySelector('.log-stats-bar').style.display = '';
}

function deleteRow(row) {
    row.remove();
    // Update total recordings counter
    totalRecordings--;
    updateTotalRecordings();

    // Recalculate end time from remaining rows
    const remainingRows = dogLogBody.querySelectorAll('tr:not(.placeholder-row)');
    if (remainingRows.length === 0) {
        logSessionEndDate = null;
    } else {
        // Last row in the table is the most recent detection
        const lastRow = remainingRows[remainingRows.length - 1];
        logSessionEndDate = lastRow.detectionDate || null;
    }
    updateLogSessionTimes();
}

function addToDogLog(timestamp, soundName, confidence, audioData, sampleRate, detectionDate, sourceFileName) {
    // Remove placeholder rows when first real entry is added
    clearPlaceholders();

    // Encode audio immediately as a compact WAV Uint8Array and release the Float32Array.
    // This halves per-recording memory (16-bit PCM vs 32-bit float) and lets the
    // original buffer be garbage-collected rather than accumulating for the whole session.
    let audioWav = null;
    if (audioData && sampleRate) {
        const pcm = new Int16Array(audioData.length);
        const maxAmp = audioData.reduce((m, v) => Math.max(m, Math.abs(v)), 0) || 1;
        for (let i = 0; i < audioData.length; i++) {
            pcm[i] = Math.max(-32768, Math.min(32767, (audioData[i] / maxAmp) * 32768));
        }
        audioWav = createWAVBuffer(pcm, sampleRate);
    }

    const row = document.createElement('tr');
    const now = detectionDate || new Date();
    const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const tz = Intl.DateTimeFormat().resolvedOptions().timeZone;
    const dtParts = new Intl.DateTimeFormat('en-US', {
        timeZone: tz,
        year: 'numeric', month: 'numeric', day: 'numeric',
        hour: 'numeric', minute: '2-digit', second: '2-digit',
        hourCycle: 'h23'
    }).formatToParts(now);
    const getPart = type => { const p = dtParts.find(x => x.type === type); return p ? parseInt(p.value) : 0; };
    const day = getPart('day');
    const month = monthNames[getPart('month') - 1];
    const year = getPart('year');
    const hours = getPart('hour');
    const minutes = String(getPart('minute')).padStart(2, '0');
    const seconds = String(getPart('second')).padStart(2, '0');
    const ampm = hours >= 12 ? 'pm' : 'am';
    const displayHours = hours % 12 || 12;

    // Format day with ordinal suffix
    const getOrdinalSuffix = (day) => {
        if (day > 3 && day < 21) return 'th';
        switch (day % 10) {
            case 1: return 'st';
            case 2: return 'nd';
            case 3: return 'rd';
            default: return 'th';
        }
    };

    const formattedTimestamp = `${day}${getOrdinalSuffix(day)} ${month} ${year}, ${displayHours}:${minutes}:${seconds}${ampm}`;

    const playButton = document.createElement('button');
    playButton.innerHTML = '▶';
    playButton.className = 'play-btn';
    playButton.addEventListener('click', () => {
        // Reset any currently playing button
        if (currentPlayingButton && currentPlayingButton !== playButton) {
            currentPlayingButton.innerHTML = '▶';
        }
        currentPlayingButton = playButton;
        playAudioWav(audioWav);
    });

    const deleteButton = document.createElement('button');
    deleteButton.innerHTML = '×';
    deleteButton.className = 'delete-btn';
    deleteButton.addEventListener('click', () => {
        deleteRow(row);
    });

    const fileLabel = sourceFileName
        ? `<span class="log-source-file">${sourceFileName}</span>`
        : '';
    row.innerHTML = `
        <td>${formattedTimestamp}${fileLabel}</td>
        <td>${soundName}</td>
    `;
    const playCell = document.createElement('td');
    playCell.appendChild(playButton);
    row.appendChild(playCell);

    const deleteCell = document.createElement('td');
    deleteCell.appendChild(deleteButton);
    row.appendChild(deleteCell);

    // Store pre-encoded WAV bytes on the row for saving/export
    row.audioWav = audioWav;
    row.soundName = soundName;
    row.timestamp = formattedTimestamp;
    row.detectionDate = now;

    dogLogBody.appendChild(row);

    // Update total recordings counter
    totalRecordings++;
    updateTotalRecordings();

    // Update end time to this detection's timestamp
    logSessionEndDate = detectionDate || new Date();
    updateLogSessionTimes();
}

function log(message) {
    console.log(`[DogBarkDetector] ${message}`);
}

function startWakeAudio() {
    try {
        // Create a silent audio buffer
        const bufferSize = audioContext.sampleRate * 2; // 2 seconds of audio
        const buffer = audioContext.createBuffer(1, bufferSize, audioContext.sampleRate);
        const data = buffer.getChannelData(0);

        // Fill with silence (very low amplitude noise to prevent optimization)
        for (let i = 0; i < bufferSize; i++) {
            data[i] = Math.random() * 0.0001; // Very quiet noise
        }

        // Create source and connect to destination
        wakeAudioSource = audioContext.createBufferSource();
        wakeAudioSource.buffer = buffer;
        wakeAudioSource.loop = true;
        wakeAudioSource.connect(audioContext.destination);

        // Start playing
        wakeAudioSource.start();
        log('Wake audio started');
    } catch (error) {
        log(`ERROR: Failed to start wake audio - ${error.message}`);
    }
}

function stopWakeAudio() {
    try {
        if (wakeAudioSource) {
            wakeAudioSource.stop();
            wakeAudioSource.disconnect();
            wakeAudioSource = null;
            log('Wake audio stopped');
        }
    } catch (error) {
        log(`ERROR: Failed to stop wake audio - ${error.message}`);
    }
}



function showToast(message) {
    const toast = document.getElementById('toast');
    toast.textContent = message;
    toast.style.display = 'block';

    // Remove any existing fade-out class
    toast.classList.remove('fade-out');

    // Hide after 1.5 seconds
    setTimeout(() => {
        toast.classList.add('fade-out');
        setTimeout(() => {
            toast.style.display = 'none';
        }, 300); // Match animation duration
    }, 1500);
}






async function playAudio(audioData, sampleRate) {
    try {
        // Work on a copy to avoid mutating the original audio data
        const normalizedData = new Float32Array(audioData);

        // Normalize audio to prevent quiet playback
        const maxAmp = Math.max(...normalizedData.map(Math.abs));
        if (maxAmp > 0) {
            for (let i = 0; i < normalizedData.length; i++) {
                normalizedData[i] = normalizedData[i] / maxAmp;
            }
        }

        // Convert Float32Array to 16-bit PCM
        const pcmData = new Int16Array(normalizedData.length);
        for (let i = 0; i < normalizedData.length; i++) {
            pcmData[i] = Math.max(-32768, Math.min(32767, normalizedData[i] * 32768));
        }

        // Create WAV file in memory
        const wavBuffer = createWAVBuffer(pcmData, sampleRate);
        const blob = new Blob([wavBuffer], { type: 'audio/wav' });
        const audioUrl = URL.createObjectURL(blob);

        // Use HTML5 Audio element for playback
        const audio = new Audio(audioUrl);
        audio.volume = 1.0;

        audio.oncanplay = () => {
            audio.play().then(() => {
                // Change button to pause icon when playing starts
                if (currentPlayingButton) {
                    currentPlayingButton.innerHTML = '⏸';
                }
            }).catch(err => {
                log(`ERROR: Audio playback failed - ${err.message}`);
            });
        };

        audio.onended = () => {
            // Reset button to play icon when audio ends
            if (currentPlayingButton) {
                currentPlayingButton.innerHTML = '▶';
                currentPlayingButton = null;
            }
            URL.revokeObjectURL(audioUrl); // Clean up the blob URL
        };

        audio.onerror = (error) => {
            // Reset button on error
            if (currentPlayingButton) {
                currentPlayingButton.innerHTML = '▶';
                currentPlayingButton = null;
            }
            log(`ERROR: Audio element error - ${error.message || 'Unknown error'}`);
            URL.revokeObjectURL(audioUrl);
        };
    } catch (error) {
        log(`ERROR: Creating audio failed - ${error.message}`);
    }
}

function playAudioWav(wavData) {
    if (!wavData) return;
    try {
        const blob = new Blob([wavData], { type: 'audio/wav' });
        const audioUrl = URL.createObjectURL(blob);
        const audio = new Audio(audioUrl);
        audio.volume = 1.0;
        audio.oncanplay = () => {
            audio.play().then(() => {
                if (currentPlayingButton) currentPlayingButton.innerHTML = '⏸';
            }).catch(err => { log(`ERROR: Audio playback failed - ${err.message}`); });
        };
        audio.onended = () => {
            if (currentPlayingButton) { currentPlayingButton.innerHTML = '▶'; currentPlayingButton = null; }
            URL.revokeObjectURL(audioUrl);
        };
        audio.onerror = () => {
            if (currentPlayingButton) { currentPlayingButton.innerHTML = '▶'; currentPlayingButton = null; }
            URL.revokeObjectURL(audioUrl);
        };
    } catch (error) {
        log(`ERROR: Creating audio failed - ${error.message}`);
    }
}

function audioDataToWAV(audioData, sampleRate) {
    // Convert Float32Array to 16-bit PCM
    const pcmData = new Int16Array(audioData.length);
    for (let i = 0; i < audioData.length; i++) {
        pcmData[i] = Math.max(-32768, Math.min(32767, audioData[i] * 32768));
    }
    return createWAVBuffer(pcmData, sampleRate);
}

function wavToAudioData(wavBuffer, targetSampleRate) {
    // Parse WAV header
    const view = new DataView(wavBuffer.buffer || wavBuffer);
    const sampleRate = view.getUint32(24, true);
    const numChannels = view.getUint16(22, true);
    const bitsPerSample = view.getUint16(34, true);

    // Find data chunk
    let dataOffset = 44; // Default WAV header size
    if (view.getUint32(36, true) === 0x64617461) { // 'data'
        dataOffset = 44;
    }

    // Extract PCM data
    const dataSize = view.getUint32(40, true);
    const numSamples = dataSize / (bitsPerSample / 8) / numChannels;
    const pcmData = new Int16Array(wavBuffer, dataOffset, numSamples);

    // Convert to Float32Array
    const audioData = new Float32Array(pcmData.length);
    for (let i = 0; i < pcmData.length; i++) {
        audioData[i] = pcmData[i] / 32768.0;
    }

    // Resample if needed
    if (sampleRate !== targetSampleRate) {
        const ratio = targetSampleRate / sampleRate;
        const newLength = Math.floor(audioData.length * ratio);
        const resampledData = new Float32Array(newLength);
        for (let i = 0; i < newLength; i++) {
            const index = i / ratio;
            const low = Math.floor(index);
            const high = Math.min(low + 1, audioData.length - 1);
            const weight = index - low;
            resampledData[i] = audioData[low] * (1 - weight) + audioData[high] * weight;
        }
        return resampledData;
    }

    return audioData;
}

function createWAVBuffer(pcmData, sampleRate) {
    const header = new ArrayBuffer(44);
    const view = new DataView(header);

    // RIFF chunk descriptor
    view.setUint8(0, 0x52); // 'R'
    view.setUint8(1, 0x49); // 'I'
    view.setUint8(2, 0x46); // 'F'
    view.setUint8(3, 0x46); // 'F'

    const fileSize = 36 + pcmData.length * 2; // 36 + data size
    view.setUint32(4, fileSize, true); // File size

    // WAVE format
    view.setUint8(8, 0x57); // 'W'
    view.setUint8(9, 0x41); // 'A'
    view.setUint8(10, 0x56); // 'V'
    view.setUint8(11, 0x45); // 'E'

    // Format chunk
    view.setUint8(12, 0x66); // 'f'
    view.setUint8(13, 0x6D); // 'm'
    view.setUint8(14, 0x74); // 't'
    view.setUint8(15, 0x20); // ' '

    view.setUint32(16, 16, true); // Chunk size
    view.setUint16(20, 1, true); // Audio format (PCM)
    view.setUint16(22, 1, true); // Number of channels
    view.setUint32(24, sampleRate, true); // Sample rate
    view.setUint32(28, sampleRate * 2, true); // Byte rate
    view.setUint16(32, 2, true); // Block align
    view.setUint16(34, 16, true); // Bits per sample

    // Data chunk
    view.setUint8(36, 0x64); // 'd'
    view.setUint8(37, 0x61); // 'a'
    view.setUint8(38, 0x74); // 't'
    view.setUint8(39, 0x61); // 'a'

    view.setUint32(40, pcmData.length * 2, true); // Data size

    // Combine header and PCM data
    const wavBuffer = new Uint8Array(header.byteLength + pcmData.length * 2);
    wavBuffer.set(new Uint8Array(header), 0);
    wavBuffer.set(new Uint8Array(pcmData.buffer), header.byteLength);

    return wavBuffer;
}

function generateHtmlBlob() {
    const rows = dogLogBody.querySelectorAll('tr:not(.placeholder-row)');
    if (rows.length === 0) {
        return null;
    }

    let htmlContent = `
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Dog Barking Log - ${new Date().toLocaleDateString()}</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        h1 { color: #333; }
        .total-recordings { font-size: 18px; color: #666; margin-bottom: 10px; }
        table { width: 100%; border-collapse: collapse; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        button { padding: 5px 10px; margin: 2px; cursor: pointer; }
        .play-btn { background-color: #007bff; color: white; border: none; border-radius: 3px; }
        .delete-btn { background-color: #dc3545; color: white; border: none; border-radius: 3px; }
    </style>
</head>
<body>
    <h1>Dog Barking Log - ${new Date().toLocaleDateString()}</h1>
    <p>Generated on ${new Date().toLocaleString()}</p>
    <div class="total-recordings">Total Recordings = ${totalRecordings} | Start Time = ${formatLogTime(logSessionStartDate)} | End Time = ${formatLogTime(logSessionEndDate)}</div>
    <table>
        <thead>
            <tr>
                <th>Timestamp</th>
                <th>Sound Recorded</th>
                <th>Play</th>
            </tr>
        </thead>
        <tbody>
`;

    rows.forEach((row, index) => {
        if (row.audioWav) {
            const base64Wav = btoa(String.fromCharCode(...row.audioWav));

            htmlContent += `
            <tr>
                <td>${row.timestamp}</td>
                <td>${row.soundName}</td>
                <td><button class="play-btn" onclick="playAudio('data:audio/wav;base64,${base64Wav}')">▶</button></td>
            </tr>
`;
        }
    });

    htmlContent += `
        </tbody>
    </table>
    <div style="margin-top: 30px; padding: 15px; background-color: #f8f8f8; border: 1px solid #ddd; border-radius: 4px; text-align: center; font-size: 14px; color: #666;">
        Generated with <a href="https://dogbarkingdetector.com" target="_blank" style="color: #007bff; text-decoration: none;">dogbarkingdetector.com</a>
    </div>
    <script>
        function playAudio(dataUrl) {
            const audio = new Audio(dataUrl);
            audio.play().catch(err => console.error('Playback error:', err));
        }
    </script>
</body>
</html>
`;

    return new Blob([htmlContent], { type: 'text/html' });
}

function saveAsHtml() {
    const blob = generateHtmlBlob();
    if (!blob) {
        showToast('No dog log entries to save');
        return;
    }

    // Create and download the HTML file
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dog-log-${new Date().toISOString().split('T')[0]}.html`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    showToast('Dog log saved as HTML file');
}

function saveAsCsv() {
    const rows = dogLogBody.querySelectorAll('tr:not(.placeholder-row)');
    if (rows.length === 0) {
        showToast('No dog log entries to save');
        return;
    }

    let csvContent = `Total Recordings = ${totalRecordings}\nStart Time = ${formatLogTime(logSessionStartDate)}\nEnd Time = ${formatLogTime(logSessionEndDate)}\nTimestamp,Sound Recorded\n`;

    rows.forEach((row) => {
        if (row.timestamp && row.soundName) {
            // Escape commas and quotes in CSV
            const escapedTimestamp = row.timestamp.replace(/"/g, '""');
            const escapedSoundName = row.soundName.replace(/"/g, '""');
            csvContent += `"${escapedTimestamp}","${escapedSoundName}"\n`;
        }
    });

    // Add footer
    csvContent += '\n"Generated with dogbarkingdetector.com","https://dogbarkingdetector.com"';

    // Create and download the CSV file
    const blob = new Blob([csvContent], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `dog-log-${new Date().toISOString().split('T')[0]}.csv`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    showToast('Dog log saved as CSV file');
}



// Initialize on load
// Accordion functionality
const accordions = document.getElementsByClassName("accordion");

for (let i = 0; i < accordions.length; i++) {
    accordions[i].addEventListener("click", function() {
        this.classList.toggle("active");
        const panel = this.nextElementSibling;
        if (panel.style.display === "block") {
            panel.style.display = "none";
        } else {
            panel.style.display = "block";
        }
    });
}


function handleShareClick() {
    if (hasShared && lastShareUrl) {
        // User has already shared, show the result modal directly
        document.getElementById('shareLinkInput').value = lastShareUrl;
        document.getElementById('shareResultModal').style.display = 'flex';
    } else {
        // First time sharing, show confirmation modal
        showShareConfirmModal();
    }
}

function showShareConfirmModal() {
    const blob = generateHtmlBlob();
    if (!blob) {
        showToast('No dog log entries to share');
        return;
    }

    // Check file size (0x0.st allows up to 512MB, but we'll be conservative)
    if (blob.size > 100 * 1024 * 1024) { // 100MB limit
        showToast('Log file is too large to share (over 100MB)');
        return;
    }

    document.getElementById('shareConfirmModal').style.display = 'flex';
}

function hideShareConfirmModal() {
    document.getElementById('shareConfirmModal').style.display = 'none';

    // Reset progress bar and button states
    const progressContainer = document.getElementById('shareProgressContainer');
    const progressFill = document.getElementById('shareProgressFill');
    const cancelBtn = document.getElementById('shareCancelBtn');
    const confirmBtn = document.getElementById('shareConfirmBtn');

    progressContainer.style.display = 'none';
    progressFill.style.width = '0%';
    cancelBtn.disabled = false;
    confirmBtn.disabled = false;
}

function hideShareResultModal() {
    document.getElementById('shareResultModal').style.display = 'none';
}

async function shareLog() {
    const blob = generateHtmlBlob();
    if (!blob) {
        showToast('No dog log entries to share');
        return;
    }

    // Show progress bar and disable buttons
    const progressContainer = document.getElementById('shareProgressContainer');
    const progressFill = document.getElementById('shareProgressFill');
    const progressText = document.getElementById('shareProgressText');
    const cancelBtn = document.getElementById('shareCancelBtn');
    const confirmBtn = document.getElementById('shareConfirmBtn');

    progressContainer.style.display = 'block';
    progressFill.style.width = '0%';
    progressText.textContent = 'Preparing upload...';
    cancelBtn.disabled = true;
    confirmBtn.disabled = true;

    try {
        const array = new Uint8Array(4);
        crypto.getRandomValues(array);
        const shortId = Array.from(array, byte => byte.toString(36)).join('').substring(0, 5);
        const filename = `${shortId}.html`;

        const form = new FormData();
        form.append('file', blob, filename);

        // Update progress
        progressFill.style.width = '25%';
        progressText.textContent = 'Uploading...';

        const response = await fetch('https://dogbark-upload.jatacid.workers.dev/', {
            method: 'POST',
            body: form
        });

        if (!response.ok) {
            throw new Error(`Upload failed: ${response.status}`);
        }

        // Update progress to complete
        progressFill.style.width = '100%';
        progressText.textContent = 'Upload complete!';

        const shareUrl = `${window.location.host}/log/${shortId}`;

        // Store share state
        hasShared = true;
        lastShareUrl = shareUrl;

        // Hide confirm modal and show result modal
        hideShareConfirmModal();
        document.getElementById('shareLinkInput').value = shareUrl;
        document.getElementById('shareResultModal').style.display = 'flex';

        showToast('Log uploaded successfully!');

    } catch (error) {
        log(`Share error: ${error.message}`);
        showToast('Upload failed — please check your connection or try again later.');

        // Reset modal state on error
        progressContainer.style.display = 'none';
        cancelBtn.disabled = false;
        confirmBtn.disabled = false;
    }
}

function copyShareLink() {
    const input = document.getElementById('shareLinkInput');
    const urlWithProtocol = 'https://' + input.value;
    input.select();
    input.setSelectionRange(0, 99999); // For mobile devices

    try {
        // Use the URL with protocol for copying
        const tempInput = document.createElement('input');
        tempInput.value = urlWithProtocol;
        document.body.appendChild(tempInput);
        tempInput.select();
        tempInput.setSelectionRange(0, 99999);
        document.execCommand('copy');
        document.body.removeChild(tempInput);
        showToast('Link copied to clipboard!');
    } catch (error) {
        // Fallback for browsers that don't support execCommand
        navigator.clipboard.writeText(urlWithProtocol).then(() => {
            showToast('Link copied to clipboard!');
        }).catch(() => {
            showToast('Failed to copy link');
        });
    }
}

function openShareLink() {
    const input = document.getElementById('shareLinkInput');
    const url = input.value;
    if (url) {
        const fullUrl = 'https://' + url;
        window.open(fullUrl, '_blank');
    }
}

function shareApp() {
    const url = window.location.href;
    const title = 'Dog Barking Detector';
    const text = 'Check out this open source dog barking detector, perfect for monitoring a noisy pet!';

    if (navigator.share) {
        // Use native share API
        navigator.share({
            title: title,
            text: text,
            url: url
        }).catch(err => {
            log(`Share error: ${err.message}`);
        });
    } else {
        // Fallback: copy to clipboard
        const shareText = `${title}\n${text}\n${url}`;
        if (navigator.clipboard) {
            navigator.clipboard.writeText(shareText).then(() => {
                showToast('App link copied to clipboard!');
            }).catch(() => {
                fallbackCopy(shareText);
            });
        } else {
            fallbackCopy(shareText);
        }
    }
}

function fallbackCopy(text) {
    const textArea = document.createElement('textarea');
    textArea.value = text;
    document.body.appendChild(textArea);
    textArea.select();
    try {
        document.execCommand('copy');
        showToast('App link copied to clipboard!');
    } catch (err) {
        showToast('Unable to copy link. Please copy manually.');
    }
    document.body.removeChild(textArea);
}

function handleDragOver(event) {
    event.preventDefault();
    dropZone.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    dropZone.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    dropZone.classList.remove('dragover');

    const files = event.dataTransfer.files;
    if (files.length > 0) {
        addFiles(Array.from(files));
    }
}

function cancelProcessing() {
    if (isProcessingFile) {
        isProcessingFile = false;
        showToast('File processing cancelled');

        // Reset UI
        fileProgress.style.display = 'none';
        cancelProcessBtn.style.display = 'none';
        updateProcessButtonState();

        // Reset file list item states
        fileListEl.querySelectorAll('.file-list-item').forEach(item => {
            item.classList.remove('processing');
            const statusEl = item.querySelector('.file-status');
            if (statusEl && statusEl.textContent === '⏳') statusEl.textContent = '';
        });
    }
}

function handleFileSelect(event) {
    const files = Array.from(event.target.files);
    if (files.length === 0) return;
    addFiles(files);
    // Reset input so the same files can be re-selected
    fileInput.value = '';
}

function addFiles(files) {
    const supportedVideoTypes = ['video/mp4', 'video/webm', 'video/ogg', 'video/quicktime'];
    let rejectedFormat = 0;
    let rejectedType = 0;

    for (const file of files) {
        if (file.type.startsWith('audio/')) {
            selectedFiles.push(file);
        } else if (file.type.startsWith('video/')) {
            if (supportedVideoTypes.includes(file.type)) {
                selectedFiles.push(file);
            } else {
                rejectedFormat++;
            }
        } else {
            rejectedType++;
        }
    }

    if (rejectedFormat > 0) {
        showToast(`${rejectedFormat} video file(s) skipped - unsupported format. Use MP4 or WebM.`);
    }
    if (rejectedType > 0) {
        showToast(`${rejectedType} file(s) skipped - not an audio or video file.`);
    }

    renderFileList();
    updateProcessButtonState();
}

function renderFileList() {
    if (selectedFiles.length === 0) {
        fileListEl.style.display = 'none';
        fileListEl.innerHTML = '';
        return;
    }

    fileListEl.style.display = 'flex';
    fileListEl.innerHTML = '';

    if (selectedFiles.length > 1) {
        const header = document.createElement('div');
        header.className = 'file-list-header';
        header.innerHTML = `<span class="file-list-count">${selectedFiles.length} files selected</span>`;
        const clearAllBtn = document.createElement('button');
        clearAllBtn.className = 'file-clear-all';
        clearAllBtn.textContent = 'Clear All';
        clearAllBtn.addEventListener('click', () => {
            selectedFiles.length = 0;
            renderFileList();
            updateProcessButtonState();
        });
        header.appendChild(clearAllBtn);
        fileListEl.appendChild(header);
    }

    selectedFiles.forEach((file, index) => {
        const item = document.createElement('div');
        item.className = 'file-list-item';
        item.draggable = true;
        item.dataset.index = index;

        const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
        const isLarge = file.size > 100 * 1024 * 1024;
        const sizeStyle = isLarge ? ' style="color:#e05555;"' : '';
        const sizeTitle = isLarge ? ' title="Large file - may slow down your browser"' : '';

        item.innerHTML = `
            <span class="drag-handle">⠿</span>
            <span class="file-index">${index + 1}.</span>
            <span class="file-name" title="${file.name}">${file.name}</span>
            <span class="file-size"${sizeStyle}${sizeTitle}>${sizeMB} MB</span>
            <span class="file-status"></span>
        `;

        const removeBtn = document.createElement('button');
        removeBtn.className = 'file-remove';
        removeBtn.innerHTML = '×';
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            selectedFiles.splice(index, 1);
            renderFileList();
            updateProcessButtonState();
        });
        item.appendChild(removeBtn);

        // Drag reorder events (mouse/desktop)
        item.addEventListener('dragstart', (e) => {
            item.classList.add('dragging');
            e.dataTransfer.effectAllowed = 'move';
            e.dataTransfer.setData('text/plain', index);
        });
        item.addEventListener('dragend', () => {
            item.classList.remove('dragging');
            fileListEl.querySelectorAll('.file-list-item').forEach(el => el.classList.remove('drag-over'));
        });
        item.addEventListener('dragover', (e) => {
            e.preventDefault();
            e.dataTransfer.dropEffect = 'move';
            item.classList.add('drag-over');
        });
        item.addEventListener('dragleave', () => {
            item.classList.remove('drag-over');
        });
        item.addEventListener('drop', (e) => {
            e.preventDefault();
            item.classList.remove('drag-over');
            const fromIndex = parseInt(e.dataTransfer.getData('text/plain'));
            const toIndex = index;
            if (fromIndex !== toIndex) {
                const [moved] = selectedFiles.splice(fromIndex, 1);
                selectedFiles.splice(toIndex, 0, moved);
                renderFileList();
            }
        });

        // Touch reorder events (tap devices)
        const handle = item.querySelector('.drag-handle');
        let touchDragIndex = null;
        let touchClone = null;
        let touchMoved = false;

        handle.addEventListener('touchstart', (e) => {
            touchDragIndex = index;
            touchMoved = false;
            touchStartY = e.touches[0].clientY;
            // Create a floating clone for visual feedback
            touchClone = item.cloneNode(true);
            touchClone.style.position = 'fixed';
            touchClone.style.zIndex = '9999';
            touchClone.style.width = item.offsetWidth + 'px';
            touchClone.style.opacity = '0.85';
            touchClone.style.pointerEvents = 'none';
            touchClone.style.boxShadow = '0 4px 12px rgba(0,0,0,0.25)';
            touchClone.style.left = item.getBoundingClientRect().left + 'px';
            touchClone.style.top = e.touches[0].clientY - item.offsetHeight / 2 + 'px';
            document.body.appendChild(touchClone);
            item.classList.add('dragging');
        }, { passive: true });

        handle.addEventListener('touchmove', (e) => {
            if (touchDragIndex === null) return;
            e.preventDefault();
            touchMoved = true;
            const touchY = e.touches[0].clientY;
            if (touchClone) {
                touchClone.style.top = touchY - item.offsetHeight / 2 + 'px';
            }
            // Highlight the item being hovered over
            const items = fileListEl.querySelectorAll('.file-list-item');
            items.forEach(el => el.classList.remove('drag-over'));
            const target = document.elementFromPoint(e.touches[0].clientX, touchY);
            if (target) {
                const targetItem = target.closest('.file-list-item');
                if (targetItem && targetItem !== item && fileListEl.contains(targetItem)) {
                    targetItem.classList.add('drag-over');
                }
            }
        }, { passive: false });

        handle.addEventListener('touchend', (e) => {
            if (touchDragIndex === null) return;
            if (touchClone) {
                touchClone.remove();
                touchClone = null;
            }
            item.classList.remove('dragging');
            const items = fileListEl.querySelectorAll('.file-list-item');
            items.forEach(el => el.classList.remove('drag-over'));

            if (touchMoved) {
                const touchY = e.changedTouches[0].clientY;
                const target = document.elementFromPoint(e.changedTouches[0].clientX, touchY);
                if (target) {
                    const targetItem = target.closest('.file-list-item');
                    if (targetItem && targetItem !== item && fileListEl.contains(targetItem)) {
                        const toIdx = parseInt(targetItem.dataset.index);
                        if (touchDragIndex !== toIdx) {
                            const [moved] = selectedFiles.splice(touchDragIndex, 1);
                            selectedFiles.splice(toIdx, 0, moved);
                            renderFileList();
                        }
                    }
                }
            }
            touchDragIndex = null;
            touchMoved = false;
        }, { passive: true });

        fileListEl.appendChild(item);
    });
}

function updateProcessButtonState() {
    if (selectedFiles.length > 0 && !isRecording && !isProcessingFile) {
        processFileBtn.disabled = false;
        processFileBtn.querySelector('.button-text').textContent = `Start Processing (${selectedFiles.length} file${selectedFiles.length > 1 ? 's' : ''})`;
    } else if (isRecording) {
        processFileBtn.disabled = true;
        processFileBtn.querySelector('.button-text').textContent = 'Recording in progress';
    } else {
        processFileBtn.disabled = true;
        processFileBtn.querySelector('.button-text').textContent = 'Start Processing';
    }
}

async function processFile() {
    if (selectedFiles.length === 0) {
        showToast('Please select files first.');
        return;
    }

    if (isProcessingFile) {
        showToast('Already processing.');
        return;
    }

    try {
        // Load models if not already loaded
        await ensureFileModelsLoaded();

        isProcessingFile = true;
        processFileBtn.disabled = true;
        processFileBtn.querySelector('.button-text').textContent = 'Processing...';
        cancelProcessBtn.style.display = 'inline-block';
        fileProgress.style.display = 'block';

        // Clear placeholder rows immediately when processing starts
        clearPlaceholders();

        // Set session start time from file start time input (or now if not set)
        if (!logSessionStartDate) {
            const anchorValue = fileStartTimeInput ? fileStartTimeInput.value : '';
            logSessionStartDate = anchorValue ? new Date(anchorValue) : new Date();
            updateLogSessionTimes();
        }

        const totalFiles = selectedFiles.length;
        fileTimeAccumulatedOffset = 0;

        for (let fileIdx = 0; fileIdx < totalFiles; fileIdx++) {
            if (!isProcessingFile) break;

            const file = selectedFiles[fileIdx];

            // Update file list UI to show current file
            const items = fileListEl.querySelectorAll('.file-list-item');
            items.forEach((item, i) => {
                item.classList.remove('processing', 'completed');
                const statusEl = item.querySelector('.file-status');
                if (i < fileIdx) {
                    item.classList.add('completed');
                    statusEl.textContent = '✓';
                } else if (i === fileIdx) {
                    item.classList.add('processing');
                    statusEl.textContent = '⏳';
                } else {
                    statusEl.textContent = '';
                }
            });

            try {
                updateFileProgress(0, `File ${fileIdx + 1}/${totalFiles}: Decoding ${file.name}...`);

                const decodeCtx = new (window.AudioContext || window.webkitAudioContext)();
                const arrayBuffer = await file.arrayBuffer();
                const audioBuffer = await decodeCtx.decodeAudioData(arrayBuffer);

                const channelData = audioBuffer.getChannelData(0);
                const sampleRate = audioBuffer.sampleRate;
                const totalSamples = channelData.length;

                log(`Processing file ${fileIdx + 1}/${totalFiles}: ${file.name}, duration: ${(totalSamples / sampleRate).toFixed(1)}s`);

                updateFileProgress(10, `File ${fileIdx + 1}/${totalFiles}: Analyzing ${file.name}...`);

                currentProcessingFileName = totalFiles > 1 ? file.name : null;
                await processAudioFile(channelData, sampleRate, totalSamples, fileIdx, totalFiles, file.name);

                // Accumulate this file's duration so the next file's timestamps continue from here
                fileTimeAccumulatedOffset += totalSamples / sampleRate;

                // Mark completed
                if (items[fileIdx]) {
                    items[fileIdx].classList.remove('processing');
                    items[fileIdx].classList.add('completed');
                    const statusEl = items[fileIdx].querySelector('.file-status');
                    if (statusEl) statusEl.textContent = '✓';
                }
            } catch (fileError) {
                const isDecodeError = fileError instanceof DOMException || fileError.name === 'EncodingError' || fileError.name === 'NotSupportedError';
                const reason = isDecodeError
                    ? `format not supported by your browser - try MP4 or WebM`
                    : fileError.message;
                log(`Skipped ${file.name}: ${reason}`);
                showToast(`Skipped "${file.name}" - ${reason}.`);
                if (items[fileIdx]) {
                    items[fileIdx].classList.remove('processing');
                    items[fileIdx].classList.add('file-error');
                    const statusEl = items[fileIdx].querySelector('.file-status');
                    if (statusEl) statusEl.textContent = '✗';
                }
            }
        }

        fileProgress.style.display = 'none';
        processFileBtn.disabled = false;
        processFileBtn.querySelector('.button-text').textContent = `Start Processing (${selectedFiles.length} file${selectedFiles.length > 1 ? 's' : ''})`;
        cancelProcessBtn.style.display = 'none';
        isProcessingFile = false;
        document.getElementById('resetBtn').disabled = false;

        currentProcessingFileName = null;
        showToast('All files processed!');

        if (totalFiles > 1) {
            uploadModal.style.display = 'none';
            const dogLog = document.getElementById('dogLog');
            if (dogLog) dogLog.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }

    } catch (error) {
        log(`File processing error: ${error.message}`);
        showToast(`Error processing file: ${error.message}`);

        fileProgress.style.display = 'none';
        processFileBtn.disabled = false;
        updateProcessButtonState();
        cancelProcessBtn.style.display = 'none';
        isProcessingFile = false;
    }
}

function updateFileProgress(percentage, text) {
    fileProgressFill.style.width = percentage + '%';
    progressText.textContent = text;
}

async function processAudioFile(audioData, sampleRate, totalSamples, fileIdx, totalFiles, fileName) {
    // Reset buffers for file processing
    windowBuffer = new Float32Array(WINDOW_SIZE);
    saveBuffer = new Float32Array(SAVE_BUFFER_SIZE);
    saveIndex = 0;
    bufferFilled = false;
    windowPosition = 0;
    predictionBuffer = [];
    predictionCount = 0;
    fileCurrentTime = 0;

    const filePrefix = totalFiles > 1 ? `File ${fileIdx + 1}/${totalFiles}: ` : '';

    // Resample to 16kHz if needed
    let processedData = audioData;
    if (sampleRate !== 16000) {
        processedData = resampleAudio(audioData, sampleRate, 16000);
        sampleRate = 16000;
    }

    const chunkSize = 10000;
    let processedSamples = 0;

    for (let i = 0; i < processedData.length; i += chunkSize) {
        if (!isProcessingFile) break;

        const chunk = processedData.slice(i, i + chunkSize);
        processedSamples += chunk.length;

        fileCurrentTime = processedSamples / sampleRate;

        const progress = Math.min(90, 10 + (processedSamples / processedData.length) * 80);
        updateFileProgress(progress, `${filePrefix}${Math.round(fileCurrentTime * 10) / 10}s processed`);

        await processAudioChunk(chunk, sampleRate);

        await yieldToMain();
    }

    updateFileProgress(100, `${filePrefix}Complete`);
}

let _donationInterstitialCallback = null;

function showDonationInterstitial(callback) {
    _donationInterstitialCallback = callback;
    document.getElementById('donationInterstitialModal').style.display = 'flex';
}

function hideDonationInterstitial() {
    document.getElementById('donationInterstitialModal').style.display = 'none';
}

function initModalListeners() {
    const donationContinueBtn = document.getElementById('donationInterstitialContinue');
    if (donationContinueBtn) {
        donationContinueBtn.addEventListener('click', () => {
            hideDonationInterstitial();
            if (_donationInterstitialCallback) {
                _donationInterstitialCallback();
                _donationInterstitialCallback = null;
            }
        });
    }

    const donationModal = document.getElementById('donationInterstitialModal');
    if (donationModal) {
        donationModal.addEventListener('click', function(e) {
            if (e.target === donationModal) hideDonationInterstitial();
        });
    }

    const shareCancelBtn = document.getElementById('shareCancelBtn');
    const shareConfirmBtn = document.getElementById('shareConfirmBtn');
    const shareCloseBtn = document.getElementById('shareCloseBtn');
    const copyLinkBtn = document.getElementById('copyLinkBtn');
    const openLinkBtn = document.getElementById('openLinkBtn');

    if (shareCancelBtn) shareCancelBtn.addEventListener('click', hideShareConfirmModal);
    if (shareConfirmBtn) shareConfirmBtn.addEventListener('click', shareLog);
    if (shareCloseBtn) shareCloseBtn.addEventListener('click', hideShareResultModal);
    if (copyLinkBtn) copyLinkBtn.addEventListener('click', copyShareLink);
    if (openLinkBtn) openLinkBtn.addEventListener('click', openShareLink);

    // Close modals when clicking outside
    const confirmModal = document.getElementById('shareConfirmModal');
    const resultModal = document.getElementById('shareResultModal');
    if (confirmModal) {
        confirmModal.addEventListener('click', function(e) {
            if (e.target === this) {
                // Don't allow closing if upload is in progress
                const progressContainer = document.getElementById('shareProgressContainer');
                if (progressContainer && progressContainer.style.display !== 'none') {
                    return;
                }
                hideShareConfirmModal();
            }
        });
    }
    if (resultModal) {
        resultModal.addEventListener('click', function(e) {
            if (e.target === this) hideShareResultModal();
        });
    }
}

// Scrolling spectrogram waveform visualization
let waveformLastDrawTime = 0;
const WAVEFORM_SCROLL_SPEED = 50; // ms between columns — controls scroll speed

function resizeWaveformCanvas() {
    const container = waveformCanvas.parentElement;
    // Use raw pixel dimensions (no DPR scaling) for pixel-perfect scrolling
    waveformCanvas.width = container.clientWidth;
    waveformCanvas.height = container.clientHeight;
    waveformCanvas.style.width = container.clientWidth + 'px';
    waveformCanvas.style.height = container.clientHeight + 'px';
    // Resizing clears the canvas — redraw the idle placeholder if not recording
    if (!isRecording) drawIdleWaveform();
}

function drawIdleWaveform() {
    const w = waveformCanvas.width;
    const h = waveformCanvas.height;

    waveformCtx.fillStyle = '#0a0a14';
    waveformCtx.fillRect(0, 0, w, h);

    // Deterministic pseudo-random
    let seed = 12345;
    function rand() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }

    // Generate amplitude envelope: mostly quiet with bark spikes
    const amplitudes = new Float32Array(w);

    // Bark events: position (0-1), width (pixels), intensity (0-1)
    const barks = [
        { pos: 0.08, width: 12, intensity: 0.7 },
        { pos: 0.12, width: 18, intensity: 0.9 },
        { pos: 0.15, width: 8,  intensity: 0.5 },
        { pos: 0.32, width: 22, intensity: 1.0 },
        { pos: 0.36, width: 14, intensity: 0.85 },
        { pos: 0.39, width: 10, intensity: 0.6 },
        { pos: 0.58, width: 20, intensity: 0.95 },
        { pos: 0.62, width: 16, intensity: 0.75 },
        { pos: 0.80, width: 24, intensity: 1.0 },
        { pos: 0.84, width: 12, intensity: 0.8 },
        { pos: 0.87, width: 8,  intensity: 0.55 },
    ];

    for (let x = 0; x < w; x++) {
        amplitudes[x] = 0.02 + rand() * 0.03;
    }

    // Add bark spikes with smooth attack/decay
    for (const bark of barks) {
        const cx = Math.floor(bark.pos * w);
        const halfW = Math.floor(bark.width / 2);
        for (let dx = -halfW; dx <= halfW; dx++) {
            const x = cx + dx;
            if (x < 0 || x >= w) continue;
            const t = Math.abs(dx) / halfW;
            const envelope = dx < 0
                ? Math.pow(1 - t, 0.5)
                : Math.pow(1 - t, 1.5);
            const val = bark.intensity * envelope * (0.8 + rand() * 0.2);
            amplitudes[x] = Math.max(amplitudes[x], val);
        }
    }

    // Smooth slightly
    const smoothed = new Float32Array(w);
    for (let x = 0; x < w; x++) {
        let sum = 0, count = 0;
        for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx >= 0 && nx < w) { sum += amplitudes[nx]; count++; }
        }
        smoothed[x] = sum / count;
    }

    // Draw waveform bars from bottom up
    for (let x = 0; x < w; x++) {
        const amp = smoothed[x];
        const barH = Math.max(1, amp * h * 0.95);

        waveformCtx.fillStyle = ampColor(amp);
        waveformCtx.fillRect(x, h - barH, 1, barH);
    }

    // Dim slightly to distinguish from live
    waveformCtx.fillStyle = 'rgba(10, 10, 20, 0.25)';
    waveformCtx.fillRect(0, 0, w, h);

    // Draw detection marker lines at bark peaks (matching live visualiser style)
    const peakPositions = [0.12, 0.32, 0.58, 0.80];
    waveformCtx.save();
    for (const pos of peakPositions) {
        const screenX = Math.floor(pos * w);

        // Thin vertical line
        waveformCtx.strokeStyle = 'rgba(220, 53, 69, 0.75)';
        waveformCtx.lineWidth = 1;
        waveformCtx.beginPath();
        waveformCtx.moveTo(screenX, 0);
        waveformCtx.lineTo(screenX, h);
        waveformCtx.stroke();

        // Tick/check icon at top
        const tickY = 18;
        const tickSize = 5;
        waveformCtx.strokeStyle = 'rgba(220, 53, 69, 0.95)';
        waveformCtx.lineWidth = 2;
        waveformCtx.lineCap = 'round';
        waveformCtx.beginPath();
        waveformCtx.moveTo(screenX - tickSize * 0.4, tickY);
        waveformCtx.lineTo(screenX, tickY + tickSize * 0.5);
        waveformCtx.lineTo(screenX + tickSize * 0.7, tickY - tickSize * 0.4);
        waveformCtx.stroke();

        // "Bark recorded!" label next to tick
        waveformCtx.font = '9px system-ui, sans-serif';
        waveformCtx.fillStyle = 'rgba(220, 53, 69, 0.95)';
        waveformCtx.fillText('Bark recorded!', screenX + tickSize + 4, tickY + 4);
    }
    waveformCtx.restore();
}

function ampColor(amp) {
    let r, g, b;
    if (amp < 0.3) {
        r = 30; g = 120 + Math.floor(amp / 0.3 * 60); b = 80;
    } else if (amp < 0.6) {
        const t = (amp - 0.3) / 0.3;
        r = Math.floor(30 + 200 * t);
        g = Math.floor(180 + 40 * t);
        b = Math.floor(80 - 60 * t);
    } else {
        const t = (amp - 0.6) / 0.4;
        r = 230 + Math.floor(25 * t);
        g = Math.floor(220 - 150 * t);
        b = Math.floor(20 + 10 * t);
    }
    return `rgb(${r},${g},${b})`;
}

// Spectrogram color: dark → deep blue → teal → green → yellow → red → white
function spectrogramRGB(v) {
    let r, g, b;
    if (v < 0.08) {
        // Near-silence: very dark
        const t = v / 0.08;
        r = Math.floor(5 * t); g = Math.floor(5 * t); b = Math.floor(15 * t);
    } else if (v < 0.20) {
        // Quiet: dark blue/indigo
        const t = (v - 0.08) / 0.12;
        r = Math.floor(5 + 15 * t); g = Math.floor(5 + 10 * t); b = Math.floor(15 + 60 * t);
    } else if (v < 0.35) {
        // Low-mid: blue → teal
        const t = (v - 0.20) / 0.15;
        r = Math.floor(20 - 10 * t); g = Math.floor(15 + 80 * t); b = Math.floor(75 + 30 * t);
    } else if (v < 0.50) {
        // Mid: teal → green
        const t = (v - 0.35) / 0.15;
        r = Math.floor(10 + 30 * t); g = Math.floor(95 + 80 * t); b = Math.floor(105 - 70 * t);
    } else if (v < 0.65) {
        // Mid-high: green → yellow
        const t = (v - 0.50) / 0.15;
        r = Math.floor(40 + 200 * t); g = Math.floor(175 + 50 * t); b = Math.floor(35 - 25 * t);
    } else if (v < 0.82) {
        // High: yellow → orange/red
        const t = (v - 0.65) / 0.17;
        r = Math.floor(240 + 15 * t); g = Math.floor(225 - 130 * t); b = Math.floor(10 + 5 * t);
    } else {
        // Very loud: red → bright white/pink
        const t = (v - 0.82) / 0.18;
        r = 255; g = Math.floor(95 + 140 * t); b = Math.floor(15 + 180 * t);
    }
    return [r, g, b];
}

function spectrogramCSS(v) {
    const c = spectrogramRGB(v);
    return `rgb(${c[0]},${c[1]},${c[2]})`;
}

// Two-canvas scrolling spectrogram: columns are written into an offscreen
// ring buffer canvas. Each frame we composite it onto the visible canvas at
// the correct offset — no getImageData/putImageData shifting needed.
let spectroBuffer = null;   // offscreen canvas
let spectroBufferCtx = null;
let spectroWriteHead = 0;   // next x to write in ring buffer
const SCROLL_PX = 2;        // pixels per column
let detectionMarkers = [];  // ring-buffer x positions where detections were logged

function startWaveformAnimation() {
    if (waveformAnimId) cancelAnimationFrame(waveformAnimId);
    waveformLastDrawTime = 0;

    const w = waveformCanvas.width;
    const h = waveformCanvas.height;

    // Create (or resize) the offscreen ring buffer canvas
    const needsReset = !spectroBuffer || spectroBuffer.width !== w || spectroBuffer.height !== h;
    if (needsReset) {
        spectroBuffer = document.createElement('canvas');
        spectroBuffer.width = w;
        spectroBuffer.height = h;
        spectroBufferCtx = spectroBuffer.getContext('2d');
    }
    // Only clear buffer on fresh start, not resume
    if (needsReset || recordingElapsedOffset === 0) {
        spectroBufferCtx.fillStyle = '#0a0a14';
        spectroBufferCtx.fillRect(0, 0, w, h);
        spectroWriteHead = 0;
        detectionMarkers = [];

        waveformCtx.fillStyle = '#0a0a14';
        waveformCtx.fillRect(0, 0, w, h);
    }

    analyserNode.fftSize = 512;
    analyserNode.smoothingTimeConstant = 0.35;
    analyserNode.minDecibels = -90;
    analyserNode.maxDecibels = -10;

    // Pre-allocate freq data array
    const freqData = new Uint8Array(analyserNode.frequencyBinCount);

    function draw(timestamp) {
        if (!isRecording || !analyserNode) return;

        if (timestamp - waveformLastDrawTime < WAVEFORM_SCROLL_SPEED) {
            waveformAnimId = requestAnimationFrame(draw);
            return;
        }
        waveformLastDrawTime = timestamp;

        const w = waveformCanvas.width;
        const h = waveformCanvas.height;

        analyserNode.getByteFrequencyData(freqData);

        // Write new column into ring buffer at writeHead
        const x = spectroWriteHead;

        // Clear the column
        spectroBufferCtx.fillStyle = '#0a0a14';
        spectroBufferCtx.fillRect(x, 0, SCROLL_PX, h);

        // Draw frequency bins: low freq at bottom, high at top
        const usableBins = Math.floor(freqData.length * 0.7);
        for (let i = 0; i < usableBins; i++) {
            const val = freqData[i] / 255;
            const boosted = Math.min(1, Math.pow(val, 0.6) * 1.3);
            if (boosted < 0.03) continue;

            spectroBufferCtx.fillStyle = spectrogramCSS(boosted);
            const yTop = h - ((i + 1) / usableBins) * h;
            const binH = Math.max(1, Math.ceil(h / usableBins));
            spectroBufferCtx.fillRect(x, yTop, SCROLL_PX, binH);
        }

        // Advance write head (wraps around)
        spectroWriteHead = (spectroWriteHead + SCROLL_PX) % w;

        // Composite ring buffer onto visible canvas:
        // Draw from writeHead→end, then 0→writeHead
        // This makes the newest column appear on the right edge
        const readStart = spectroWriteHead;
        const rightChunkW = w - readStart;

        waveformCtx.clearRect(0, 0, w, h);
        if (rightChunkW > 0) {
            waveformCtx.drawImage(spectroBuffer, readStart, 0, rightChunkW, h, 0, 0, rightChunkW, h);
        }
        if (readStart > 0) {
            waveformCtx.drawImage(spectroBuffer, 0, 0, readStart, h, rightChunkW, 0, readStart, h);
        }

        // Draw detection marker lines
        if (detectionMarkers.length > 0) {
            // Remove markers that have been scrolled off (overwritten by the write head)
            detectionMarkers = detectionMarkers.filter(mx => {
                // A marker is stale if the write head has passed over it
                // Check if mx is in the "already overwritten" zone
                const dist = (spectroWriteHead - mx + w) % w;
                return dist < w - SCROLL_PX;
            });

            waveformCtx.save();
            for (const mx of detectionMarkers) {
                // Convert ring-buffer x to visible canvas x
                let screenX;
                if (mx >= readStart) {
                    screenX = mx - readStart;
                } else {
                    screenX = (w - readStart) + mx;
                }

                // Draw thin vertical line
                waveformCtx.strokeStyle = 'rgba(220, 53, 69, 0.75)';
                waveformCtx.lineWidth = 1;
                waveformCtx.beginPath();
                waveformCtx.moveTo(screenX, 0);
                waveformCtx.lineTo(screenX, h);
                waveformCtx.stroke();

                // Draw tick/check icon at top
                const tickY = 8;
                const tickSize = 5;
                waveformCtx.strokeStyle = 'rgba(220, 53, 69, 0.95)';
                waveformCtx.lineWidth = 2;
                waveformCtx.lineCap = 'round';
                waveformCtx.beginPath();
                waveformCtx.moveTo(screenX - tickSize * 0.4, tickY);
                waveformCtx.lineTo(screenX, tickY + tickSize * 0.5);
                waveformCtx.lineTo(screenX + tickSize * 0.7, tickY - tickSize * 0.4);
                waveformCtx.stroke();
            }
            waveformCtx.restore();
        }

        waveformAnimId = requestAnimationFrame(draw);
    }

    waveformAnimId = requestAnimationFrame(draw);
}

function stopWaveformAnimation() {
    if (waveformAnimId) {
        cancelAnimationFrame(waveformAnimId);
        waveformAnimId = null;
    }
}

function updateRecordingTimer() {
    if (!recordingStartTime) return;
    const elapsed = Math.floor((Date.now() - recordingStartTime) / 1000 + recordingElapsedOffset);
    const hrs = Math.floor(elapsed / 3600).toString().padStart(2, '0');
    const mins = Math.floor((elapsed % 3600) / 60).toString().padStart(2, '0');
    const secs = (elapsed % 60).toString().padStart(2, '0');
    recElapsed.textContent = `${hrs}:${mins}:${secs}`;
}

window.addEventListener('load', init);
