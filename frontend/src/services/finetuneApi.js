import axios from "axios";

const api = axios.create({ baseURL: process.env.REACT_APP_API_URL });

export const startTraining = () => api.post("/api/v1/training/start");
export const getStatus = () => api.get("/api/v1/training/status");
export const infer = (instruction, input_text, use_finetuned) =>
  api.post("/api/v1/infer", { instruction, input_text, use_finetuned });
