import 'dotenv/config';
import express from 'express';
import multer from 'multer';
import fs from 'fs/promises';
import path from 'path';
import { fileURLToPath } from 'url';
import mime from 'mime-types';
import OpenAI from 'openai';
import { GoogleGenerativeAI } from '@google/generative-ai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
app.set('view engine', 'ejs');
app.set('views', path.join(__dirname, 'views'));
app.use(express.static(path.join(__dirname, 'public')));

const PORT = process.env.PORT || 3000;

// --- Multer setup (temp uploads) ---
const uploadDir = path.join(__dirname, 'tmp');
await fs.mkdir(uploadDir, { recursive: true });

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, uploadDir),
  filename: (_req, file, cb) => {
    const safe = file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_');
    cb(null, Date.now() + '_' + safe);
  }
});
const allowed = new Set(['png','jpg','jpeg','gif','bmp','webp']);
const upload = multer({
  storage,
  limits: { fileSize: 10 * 1024 * 1024 }, // 10 MB
  fileFilter: (_req, file, cb) => {
    const ext = (path.extname(file.originalname) || '').slice(1).toLowerCase();
    if (allowed.has(ext)) return cb(null, true);
    cb(new Error('Unsupported file type'));
  }
});

// --- Model clients ---
const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });
const genAI = new GoogleGenerativeAI(process.env.GOOGLE_API_KEY);

// --- Prompt & helpers ---
const turtlePrompt = `
You are a herpetology assistant. From this single turtle photo:
1) Identify the most likely turtle species (common name).
2) Give a confidence 0–100%.
3) One-sentence rationale using visible features (shell shape, scute pattern, skin color, habitat hints).
If unsure, say "Unknown (best guess: ...)" and keep confidence ≤ 50%.
Return JSON with keys: species, confidence, rationale.
`;

function safeParseJSON(txt) {
  try { return JSON.parse(txt); } catch { return null; }
}

async function callOpenAIVision(base64, mimetype) {
  const msg = [
    { role: 'system', content: 'Return only JSON. No prose.' },
    {
      role: 'user',
      content: [
        { type: 'text', text: turtlePrompt },
        { type: 'image_url', image_url: { url: `data:${mimetype};base64,${base64}` } }
      ]
    }
  ];

  const resp = await openai.chat.completions.create({
    model: 'gpt-4o-mini',
    messages: msg,
    temperature: 0.2,
    max_tokens: 250
  });

  const raw = resp.choices?.[0]?.message?.content?.trim() || '{}';
  return safeParseJSON(raw) || { species: 'Unknown', confidence: 0, rationale: 'Parse error.' };
}

async function callGeminiVision(base64, mimetype) {
  const model = genAI.getGenerativeModel({ model: 'gemini-1.5-flash' });

  const result = await model.generateContent([
    { text: 'Return only JSON. No prose.' },
    { text: turtlePrompt },
    { inlineData: { data: base64, mimeType: mimetype } }
  ]);
  const raw = result.response.text().trim();
  return safeParseJSON(raw) || { species: 'Unknown', confidence: 0, rationale: 'Parse error.' };
}

// --- Routes ---
app.get('/', (_req, res) => {
  res.render('index');
});

app.post('/identify', upload.single('photo'), async (req, res) => {
  const filePath = req.file?.path;
  if (!filePath) return res.status(400).send('No file uploaded.');

  try {
    const buffer = await fs.readFile(filePath);
    const base64 = buffer.toString('base64');
    const ext = (path.extname(filePath) || '').slice(1).toLowerCase();
    const mimetype = mime.lookup(ext) || 'application/octet-stream';

    const [openaiJson, geminiJson] = await Promise.all([
      callOpenAIVision(base64, mimetype),
      callGeminiVision(base64, mimetype)
    ]);

    res.render('result', {
      openai: openaiJson,
      gemini: geminiJson,
      base64,
      mime: mimetype
    });
  } catch (err) {
    console.error(err);
    res.status(500).send('Analysis failed.');
  } finally {
    if (filePath) {
      fs.unlink(filePath).catch(() => {});
    }
  }
});

app.use((err, _req, res, _next) => {
  console.error(err);
  res.status(500).send(err.message || 'Server error');
});

app.listen(PORT, () => {
  console.log(`Turtle ID running at http://localhost:${PORT}`);
});
