import React, { useState, useEffect, useRef } from "react";
import {
  Box, Button, CircularProgress, Alert, Typography, Paper,
  LinearProgress, Chip, Divider, Grid, Table, TableBody,
  TableCell, TableRow,
} from "@mui/material";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import CheckCircleIcon from "@mui/icons-material/CheckCircle";
import ErrorIcon from "@mui/icons-material/Error";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend,
} from "recharts";
import { startTraining, getStatus } from "../services/finetuneApi";

const STATUS_COLOR = {
  idle: "default", running: "warning",
  completed: "success", failed: "error",
};

export default function TrainingPage() {
  const [job, setJob] = useState(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState("");
  const pollRef = useRef(null);

  const fetchStatus = async () => {
    try {
      const r = await getStatus();
      setJob(r.data);
      if (r.data.status === "completed" || r.data.status === "failed") {
        clearInterval(pollRef.current);
      }
    } catch {
      // service not ready yet
    }
  };

  useEffect(() => {
    fetchStatus();
    pollRef.current = setInterval(fetchStatus, 3000);
    return () => clearInterval(pollRef.current);
  }, []);

  const handleStart = async () => {
    setStarting(true);
    setError("");
    try {
      await startTraining();
      pollRef.current = setInterval(fetchStatus, 3000);
    } catch (e) {
      setError(e.response?.data?.detail || "Failed to start training.");
    } finally {
      setStarting(false);
    }
  };

  const isRunning = job?.status === "running";
  const isCompleted = job?.status === "completed";
  const isFailed = job?.status === "failed";

  return (
    <Box>
      <Typography variant="h6" gutterBottom>Training Dashboard</Typography>

      {/* Config summary */}
      <Paper variant="outlined" sx={{ p: 2, mb: 3 }}>
        <Typography variant="subtitle2" gutterBottom color="text.secondary">
          Training Configuration
        </Typography>
        <Box sx={{ display: "flex", flexWrap: "wrap", gap: 1 }}>
          {[
            ["Base Model", "TinyLlama-1.1B"],
            ["Method", "QLoRA (4-bit)"],
            ["LoRA r", "8"],
            ["Dataset", "Alpaca (500 samples)"],
            ["Epochs", "1"],
            ["Batch Size", "4"],
            ["LR", "2e-4"],
          ].map(([k, v]) => (
            <Chip key={k} label={`${k}: ${v}`} size="small" variant="outlined" />
          ))}
        </Box>
      </Paper>

      {/* Start button */}
      <Button
        variant="contained" size="large"
        onClick={handleStart}
        disabled={isRunning || starting}
        startIcon={starting || isRunning
          ? <CircularProgress size={18} color="inherit" />
          : <PlayArrowIcon />}
        sx={{ mb: 3 }}
      >
        {isRunning ? "Training in progress…" : isCompleted ? "Re-run Training" : "Start Fine-Tuning"}
      </Button>

      {error && <Alert severity="error" sx={{ mb: 2 }}>{error}</Alert>}

      {/* Status card */}
      {job && job.status !== "idle" && (
        <Paper variant="outlined" sx={{ p: 2.5, mb: 3 }}>
          <Box sx={{ display: "flex", alignItems: "center", gap: 2, mb: 2 }}>
            <Chip
              label={job.status.toUpperCase()}
              color={STATUS_COLOR[job.status]}
              icon={isCompleted ? <CheckCircleIcon /> : isFailed ? <ErrorIcon /> : undefined}
            />
            {job.total_epochs > 0 && (
              <Typography variant="body2" color="text.secondary">
                Epoch {job.current_epoch} / {job.total_epochs}
              </Typography>
            )}
          </Box>

          {isRunning && (
            <Box sx={{ mb: 2 }}>
              <Box sx={{ display: "flex", justifyContent: "space-between", mb: 0.5 }}>
                <Typography variant="body2">Progress</Typography>
                <Typography variant="body2">{job.progress}%</Typography>
              </Box>
              <LinearProgress variant="determinate" value={job.progress} sx={{ height: 8, borderRadius: 4 }} />
            </Box>
          )}

          {isFailed && (
            <Alert severity="error" sx={{ mb: 2 }}>{job.error}</Alert>
          )}

          {/* Metrics */}
          {job.metrics && Object.keys(job.metrics).length > 0 && (
            <>
              <Divider sx={{ mb: 2 }} />
              <Typography variant="subtitle2" gutterBottom>Model Metrics</Typography>
              <Table size="small" sx={{ mb: 2 }}>
                <TableBody>
                  {Object.entries(job.metrics).map(([k, v]) => (
                    <TableRow key={k}>
                      <TableCell sx={{ color: "text.secondary", py: 0.5 }}>
                        {k.replace(/_/g, " ")}
                      </TableCell>
                      <TableCell sx={{ fontWeight: "bold", py: 0.5 }}>
                        {typeof v === "number" ? v.toLocaleString() : String(v)}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </>
          )}

          {/* Loss chart */}
          {job.loss_history?.length > 1 && (
            <>
              <Divider sx={{ mb: 2 }} />
              <Typography variant="subtitle2" gutterBottom>Training Loss</Typography>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={job.loss_history}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="step" label={{ value: "Step", position: "insideBottom", offset: -2 }} />
                  <YAxis domain={["auto", "auto"]} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="loss" stroke="#1976d2" dot={false} strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </>
          )}

          {isCompleted && job.model_path && (
            <Alert severity="success" sx={{ mt: 2 }}>
              ✅ Model saved to: <strong>{job.model_path}</strong>
            </Alert>
          )}
        </Paper>
      )}
    </Box>
  );
}
