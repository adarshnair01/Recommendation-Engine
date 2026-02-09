import React, { useState, useEffect } from 'react';
import { Search, Activity, Cpu, ShieldCheck, Clock, Settings, TrendingUp, HelpCircle } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import { fetchMetrics, fetchParams, getRecommendations } from './api';

const App = () => {
  const [userId, setUserId] = useState(185);
  const [topK, setTopK] = useState(10);
  const [metrics, setMetrics] = useState(null);
  const [params, setParams] = useState(null);
  const [recommendations, setRecommendations] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [note, setNote] = useState('');

  useEffect(() => {
    let interval;
    const loadArtifacts = async () => {
      try {
        console.log("Attempting to fetch artifacts...");
        const [m, p] = await Promise.all([fetchMetrics(), fetchParams()]);
        console.log("Artifacts loaded successfully");
        setMetrics(m);
        setParams(p);
        if (interval) clearInterval(interval);
      } catch (err) {
        console.warn('Backend not ready or artifacts missing, retrying...');
      }
    };

    loadArtifacts();
    // Poll every 5s until metrics are loaded
    interval = setInterval(() => {
      if (!metrics) loadArtifacts();
    }, 5000);

    return () => clearInterval(interval);
  }, [metrics]);

  const handleExecuteInference = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await getRecommendations(userId, topK);
      setRecommendations(data.recommendations || []);
      setNote(data.note || '');
    } catch (err) {
      setError(err.message || 'Failed to fetch recommendations');
    } finally {
      setLoading(false);
    }
  };



  return (
    <div className="flex" style={{ minHeight: '100vh' }}>
      {/* Sidebar */}
      <aside style={{ width: '280px', backgroundColor: 'var(--sidebar-bg)', borderRight: '1px solid #e2e8f0', padding: '24px' }}>
        <div style={{ textAlign: 'center', marginBottom: '32px' }}>
          <ShieldCheck size={48} color="var(--accent-primary)" style={{ margin: '0 auto' }} />
          <h2 style={{ fontSize: '1.25rem', marginTop: '12px' }}>Control Center</h2>
        </div>

        <div className="flex flex-col gap-4">
          <label style={{ color: 'var(--text-secondary)', fontSize: '0.875rem', fontWeight: 600 }}>Simulation Parameters</label>
          <div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Target User ID</span>
            <input
              type="number"
              value={userId}
              onChange={(e) => setUserId(e.target.value)}
              style={{ width: '100%', padding: '8px 12px', borderRadius: '8px', border: '1px solid #e2e8f0', marginTop: '4px' }}
            />
          </div>
          <div>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Result Count (K): {topK}</span>
            <input
              type="range"
              min="5"
              max="20"
              value={topK}
              onChange={(e) => setTopK(e.target.value)}
              style={{ width: '100%', marginTop: '4px' }}
            />
          </div>

          <div style={{ marginTop: '24px', padding: '16px', backgroundColor: '#fff', borderRadius: '12px', border: '1px solid #e2e8f0' }}>
            <h4 style={{ fontSize: '0.875rem', marginBottom: '12px' }}>System Status</h4>
            <div className="flex items-center gap-4" style={{ marginBottom: '8px' }}>
              <div style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--success)' }}></div>
              <span style={{ fontSize: '0.875rem' }}>Inference: ONLINE</span>
            </div>
            <div className="flex items-center gap-4">
              <div style={{ width: '8px', height: '8px', borderRadius: '50%', backgroundColor: 'var(--info)' }}></div>
              <span style={{ fontSize: '0.875rem' }}>Pipeline: SCHEDULED</span>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main style={{ flex: 1, padding: '40px', overflowY: 'auto' }}>
        <header style={{ marginBottom: '40px' }}>
          <h1 className="gradient-text" style={{ fontSize: '2.5rem', marginBottom: '8px' }}>Two-Tower Hybrid Recommender</h1>
          <p style={{ color: 'var(--text-secondary)', fontSize: '1.1rem' }}>Enterprise-grade personalization layer powered by TensorFlow</p>
        </header>

        {/* KPI Row */}
        <div className="grid grid-cols-4 gap-4" style={{ marginBottom: '40px' }}>
          <StatCard title="Predictive AUC" value={metrics?.final_auc ? metrics.final_auc.toFixed(4) : '--'} delta="+0.04" icon={<Activity size={20} />} />
          <StatCard title="Loss Factor" value={metrics?.final_loss ? metrics.final_loss.toFixed(4) : '--'} delta="-0.01" icon={<TrendingUp size={20} />} trend="down" />
          <StatCard title="Deployment Stability" value="99.99%" delta="0.01%" icon={<ShieldCheck size={20} />} />
          <StatCard title="Avg. Latency" value="28ms" delta="-4ms" icon={<Clock size={20} />} trend="down" />
        </div>

        {/* Execution Card */}
        <section className="glass-card">
          <div className="flex justify-between items-center" style={{ marginBottom: '24px' }}>
            <h2 style={{ fontSize: '1.5rem' }}>Inference Simulation: User #{userId}</h2>
            <button
              className="btn-primary"
              style={{ width: 'auto', minWidth: '200px' }}
              onClick={handleExecuteInference}
              disabled={loading}
            >
              {loading ? 'EXECUTING...' : '🚀 EXECUTE INFERENCE'}
            </button>
          </div>

          <AnimatePresence>
            {note && (
              <motion.div
                initial={{ opacity: 0, y: -10 }}
                animate={{ opacity: 1, y: 0 }}
                style={{ padding: '12px 16px', backgroundColor: '#fdf2f8', border: '1px solid #fbcfe8', borderRadius: '8px', color: '#be185d', marginBottom: '24px', fontSize: '0.875rem' }}
              >
                💡 Note: {note}
              </motion.div>
            )}

            {recommendations.length > 0 && (
              <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }}>


                <div>
                  <h3 style={{ fontSize: '1.125rem', marginBottom: '20px', color: 'var(--text-secondary)' }}>Data Catalog Reference</h3>
                  <div style={{ overflowX: 'auto' }}>
                    <table style={{ width: '100%', borderCollapse: 'collapse' }}>
                      <thead>
                        <tr style={{ textAlign: 'left', borderBottom: '2px solid #e2e8f0' }}>
                          <th style={{ padding: '12px', color: 'var(--text-muted)', fontSize: '0.75rem', textTransform: 'uppercase' }}>Movie ID</th>
                          <th style={{ padding: '12px', color: 'var(--text-muted)', fontSize: '0.75rem', textTransform: 'uppercase' }}>Title</th>
                          <th style={{ padding: '12px', color: 'var(--text-muted)', fontSize: '0.75rem', textTransform: 'uppercase' }}>Genres</th>
                        </tr>
                      </thead>
                      <tbody>
                        {recommendations.map((rec) => (
                          <tr key={rec.movieId} style={{ borderBottom: '1px solid #f1f5f9' }}>
                            <td style={{ padding: '12px', fontSize: '0.875rem' }}>{rec.movieId}</td>
                            <td style={{ padding: '12px', fontSize: '0.875rem', fontWeight: 500 }}>{rec.title}</td>
                            <td style={{ padding: '12px' }}>
                              <div className="flex gap-4" style={{ flexWrap: 'wrap' }}>
                                {rec.genres.split('|').map(g => (
                                  <span key={g} style={{ padding: '2px 8px', backgroundColor: '#f1f5f9', borderRadius: '4px', fontSize: '0.75rem', color: '#475569' }}>{g}</span>
                                ))}
                              </div>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </section>
      </main>
    </div>
  );
};

const StatCard = ({ title, value, delta, icon, trend = 'up' }) => (
  <div className="glass-card" style={{ marginBottom: 0, padding: '20px' }}>
    <div className="flex justify-between items-center" style={{ marginBottom: '12px' }}>
      <div style={{ padding: '8px', backgroundColor: '#f1f5f9', borderRadius: '10px', color: 'var(--accent-primary)' }}>{icon}</div>
      <span style={{ fontSize: '0.75rem', fontWeight: 600, color: trend === 'up' ? 'var(--success)' : 'var(--error)' }}>{delta}</span>
    </div>
    <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '4px' }}>{title}</div>
    <div style={{ fontSize: '1.5rem', fontWeight: 700 }}>{value}</div>
  </div>
);

export default App;
