import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const api = axios.create({
    baseURL: API_BASE_URL,
});

export const fetchMetrics = async () => {
    const response = await api.get('/artifacts/metrics');
    return response.data;
};

export const fetchParams = async () => {
    const response = await api.get('/artifacts/params');
    return response.data;
};

export const getRecommendations = async (userId, topK) => {
    const response = await api.get(`/recommend?user_id=${userId}&top_k=${topK}`);
    return response.data;
};

export default api;
