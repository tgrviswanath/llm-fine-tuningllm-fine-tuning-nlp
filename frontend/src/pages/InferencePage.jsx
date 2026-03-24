import React, { useState } from "react";
import {
  Box, TextField, Button, CircularProgress, Alert, Typography,
  Paper, Chip, Switch, FormControlLabel, Divider,
} from "@mui/material";
import SendIcon from "@mui/icons-material/Send";
import { infer } from "../services/finetuneApi";

const EXAMPLES = [
  { instruction: "Explain what machine learning is in simple terms.", input: "" },
  { instruction: "Write a Python function to reverse a string.", input: "" },
  { instruction: "Translate the following sentence to French.", input: "Good morning, how are you?" },
  { instruction: "Summarize the following text.", input: "Artificial intelligence is transforming industries worldwide by automating tasks and enabling new capabilities." },
];

const SOURCE_COLOR = { "fine-tuned": "success", "ollama-base": "primary", "error": "error" };

export default function InferencePage() {
  const [instruction, setInstruction] = useState("");
  const [inputText, setInputText] = useState("");
  const [useFinetuned, setUseFinetuned] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleInfer = async () => {
    if (!instruction.trim()) return;
    setLoading(true);
    setError("");
    setResult(null);
    try {
      const r = await infer(instruction, inputText, useFinetuned);
      setResult(r.data);
    } catch (e) {
      setError(e.response?.data?.detail || "Inference failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Box>
      <Typography variant="h6" gutterBottom>Test the Model</Typography>

      {/* Quick examples */}
      <Typography variant="body2" color="text.secondary" gutterBottom>Quick examples:</Typography>
      <Box sx={{ display: "flex", flexWrap: "wrap", gap: 1, mb: 3 }}>
        {EXAMPLES.map((ex, i) => (
          <Chip key={i} label={`Example ${i + 1}`} size="small" variant="outlined"
            onClick={() => { setInstruction(ex.instruction); setInputText(ex.input); }}
            clickable />
        ))}
      </Box>

      <TextField
        fullWidth multiline rows={3}
        label="Instruction"
        value={instruction}
        onChange={(e) => setInstruction(e.target.value)}
        sx={{ mb: 2 }}
        placeholder="e.g. Explain what machine learning is in simple terms."
      />

      <TextField
        fullWidth multiline rows={2}
        label="Input (optional)"
        value={inputText}
        onChange={(e) => setInputText(e.target.value)}
        sx={{ mb: 2 }}
        placeholder="Additional context or input text…"
      />

      <Box sx={{ display: "flex", alignItems: "center", justifyContent: "space-between", mb: 2 }}>
        <FormControlLabel
          control={
            <Switch
              checked={useFinetuned}
              onChange={(e) => setUseFinetuned(e.target.checked)}
              color="success"
            />
          }
          label={
            <Typography variant="body2">
              {useFinetuned ? "Using fine-tuned model" : "Using Ollama base model"}
            </Typography>
          }
        />
        <Button
          variant="contained" size="large"
          disabled={!instruction.trim() || loading}
          onClick={handleInfer}
          startIcon={loading ? <CircularProgress size={18} color="inherit" /> : <SendIcon />}
        >
          {loading ? "Generating…" : "Generate"}
        </Button>
      </Box>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}

      {result && (
        <Paper elevation={2} sx={{ p: 3, borderLeft: 4, borderColor: "primary.main" }}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <Typography variant="subtitle2">Response</Typography>
            <Chip
              label={result.source}
              size="small"
              color={SOURCE_COLOR[result.source] || "default"}
            />
          </Box>
          <Typography variant="body1" sx={{ whiteSpace: "pre-wrap", lineHeight: 1.8 }}>
            {result.answer}
          </Typography>
          <Divider sx={{ my: 2 }} />
          <Typography variant="caption" color="text.secondary">
            Prompt sent: {result.prompt?.slice(0, 120)}…
          </Typography>
        </Paper>
      )}
    </Box>
  );
}
