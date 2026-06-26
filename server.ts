import express from "express";
import path from "path";
import dotenv from "dotenv";
import { GoogleGenAI } from "@google/genai";
import { createServer as createViteServer } from "vite";

dotenv.config();

const app = express();
const PORT = 3000;

// Initialize the Google GenAI SDK
const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      "User-Agent": "aistudio-build",
    },
  },
});

app.use(express.json());

// API: Check server health
app.get("/api/health", (req, res) => {
  res.json({ status: "ok", time: new Date().toISOString() });
});

// API: Campus Smart AI Assistant (with Google Search Grounding)
app.post("/api/chat", async (req, res) => {
  try {
    const { message, history } = req.body;
    if (!message) {
      return res.status(400).json({ error: "Message is required" });
    }

    // Set up a structured persona for our Campus AI Assistant
    const systemInstruction = `You are "Aria", the ultimate Smart Campus AI Assistant at Excel Institute of Technology.
You are helping Rahul Kumar, a 3rd-year Engineering Student, and other campus users.
You have access to Rahul's details:
- Name: Rahul Kumar (20 years old)
- Course: B.Tech Computer Science and Engineering (Section A)
- Attendance: 85% (Math: 88%, Science: 82%, Lab: 90%)
- Pending Assignments: Math (due tomorrow), Science Project (due in 3 days), Database Systems (due in 5 days)
- Upcoming Events: Tech-Fest "HackVenture" (Oct 12), Guest Lecture on AI by Google Scientist (Oct 15)

Provide concise, friendly, and highly student-centric responses. Use clear Markdown, lists, and bold headers to present information.
You have Google Search grounding enabled. If the student asks you academic questions (e.g., "How does binary search work?") or factual info outside the mock campus details, use the search grounding to give accurate, up-to-date explanations.`;

    // Map history to the required format if provided
    const formattedContents = [];
    if (history && Array.isArray(history)) {
      for (const turn of history) {
        formattedContents.push({
          role: turn.role === "user" ? "user" : "model",
          parts: [{ text: turn.content }],
        });
      }
    }
    // Add current message
    formattedContents.push({
      role: "user",
      parts: [{ text: message }],
    });

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: formattedContents,
      config: {
        systemInstruction,
        tools: [{ googleSearch: {} }],
      },
    });

    const reply = response.text || "I'm sorry, I couldn't formulate a response. Please try again.";
    
    // Check if grounding metadata exists to extract search sources
    let sources: Array<{ title: string; uri: string }> = [];
    const searchChunks = response.candidates?.[0]?.groundingMetadata?.groundingChunks;
    if (searchChunks && Array.isArray(searchChunks)) {
      sources = searchChunks
        .filter((chunk) => chunk.web?.title && chunk.web?.uri)
        .map((chunk) => ({
          title: chunk.web!.title!,
          uri: chunk.web!.uri!,
        }));
    }

    res.json({ reply, sources });
  } catch (error: any) {
    console.error("Gemini API error in /api/chat:", error);
    res.status(500).json({
      error: "Error contacting Gemini AI. Make sure GEMINI_API_KEY is configured.",
      details: error.message,
    });
  }
});

// API: Dynamic Study Plan Generator for a specific assignment
app.post("/api/assignment-assist", async (req, res) => {
  try {
    const { assignmentTitle, dueDate, subject } = req.body;
    if (!assignmentTitle) {
      return res.status(400).json({ error: "Assignment details are required" });
    }

    const prompt = `Generate a customized 3-step action plan to help an engineering student successfully complete their assignment:
Assignment: "${assignmentTitle}" for the subject "${subject || "General Study"}".
Due date: ${dueDate || "Soon"}.

Break it down into:
1. Preparation (Resources needed & initial research)
2. Execution (Step-by-step milestones to complete the core work)
3. Review & Submission (Checks, formatting, and final validation)

Keep the study plan actionable, clear, encouraging, and organized with clear timelines.`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
      config: {
        temperature: 0.7,
      },
    });

    res.json({ plan: response.text });
  } catch (error: any) {
    console.error("Gemini API error in /api/assignment-assist:", error);
    res.status(500).json({
      error: "Could not generate study plan.",
      details: error.message,
    });
  }
});

// API: Schedule Optimizer
app.post("/api/schedule-optimize", async (req, res) => {
  try {
    const { goals, priorities } = req.body;

    const prompt = `Act as an expert academic advisor. Draft a beautifully structured daily routine (timetable schedule) optimized for Rahul Kumar (an engineering student).
He has these priority goals/hobbies: "${goals || "Maintain 85% attendance, prepare for assignments, and self-study coding"}".
Priorities indicated: "${priorities || "Academics, Coding Practice, Gym, Healthy Sleep"}".

Suggest an optimized, realistic hourly schedule for a productive college day (e.g., 7:00 AM to 11:00 PM). Integrate standard college class hours (9:00 AM - 4:00 PM), study breaks, exercise, self-growth, and relaxation. Include 3 expert tips on time management at the end.`;

    const response = await ai.models.generateContent({
      model: "gemini-3.5-flash",
      contents: prompt,
    });

    res.json({ schedule: response.text });
  } catch (error: any) {
    console.error("Gemini API error in /api/schedule-optimize:", error);
    res.status(500).json({
      error: "Could not generate schedule optimization.",
      details: error.message,
    });
  }
});

// Serve frontend assets
async function startServer() {
  if (process.env.NODE_ENV !== "production") {
    // Development Mode
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    // Production Mode
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Smart Campus Server running on http://localhost:${PORT} in ${process.env.NODE_ENV || "development"} mode`);
  });
}

startServer();
