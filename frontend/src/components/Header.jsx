import React from "react";
import { AppBar, Toolbar, Typography, Chip, Box } from "@mui/material";
import PsychologyIcon from "@mui/icons-material/Psychology";

export default function Header() {
  return (
    <AppBar position="static" sx={{ bgcolor: "#0d1117" }}>
      <Toolbar sx={{ gap: 1 }}>
        <PsychologyIcon sx={{ color: "#58a6ff" }} />
        <Typography variant="h6" fontWeight="bold">LLM Fine-Tuning</Typography>
        <Box sx={{ ml: 2, display: "flex", gap: 1 }}>
          {["QLoRA", "PEFT", "TinyLlama", "Alpaca"].map((t) => (
            <Chip key={t} label={t} size="small" variant="outlined"
              sx={{ color: "#58a6ff", borderColor: "#58a6ff" }} />
          ))}
        </Box>
      </Toolbar>
    </AppBar>
  );
}
