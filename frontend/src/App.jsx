import React, { useState } from "react";
import { Container, Tabs, Tab, Box } from "@mui/material";
import Header from "./components/Header";
import TrainingPage from "./pages/TrainingPage";
import InferencePage from "./pages/InferencePage";

export default function App() {
  const [tab, setTab] = useState(0);
  return (
    <>
      <Header />
      <Container maxWidth="lg" sx={{ py: 4 }}>
        <Tabs value={tab} onChange={(_, v) => setTab(v)} sx={{ mb: 3 }}>
          <Tab label="🏋 Training Dashboard" />
          <Tab label="🤖 Test Model" />
        </Tabs>
        <Box>
          {tab === 0 ? <TrainingPage /> : <InferencePage />}
        </Box>
      </Container>
    </>
  );
}
