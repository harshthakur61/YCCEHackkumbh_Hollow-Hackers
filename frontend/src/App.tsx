import { useState } from 'react';
import { BrowserRouter, Route, Routes, useNavigate } from 'react-router-dom';
import { Database, Stethoscope, User, Video } from 'lucide-react';
import { Doctor } from './pages/Doctor';
import { Patient } from './pages/Patient';
import { Record } from './pages/Record';

function LandingPage() {
  const navigate = useNavigate();
  const [roomId, setRoomId] = useState('room-01');

  const joinAs = (role: 'patient' | 'doctor') => {
    const cleanRoom = roomId.trim() || 'room-01';
    navigate(`/${role}?room=${encodeURIComponent(cleanRoom)}`);
  };

  return (
    <main
      style={{
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        padding: '24px 16px',
      }}
    >
      <section
        style={{
          width: '100%',
          maxWidth: '480px',
          padding: '28px',
          borderRadius: '18px',
          background: 'rgba(15, 23, 42, 0.9)',
          border: '1px solid rgba(148, 163, 184, 0.2)',
          boxShadow: '0 24px 48px rgba(0, 0, 0, 0.45)',
          display: 'flex',
          flexDirection: 'column',
          gap: '20px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
          <div
            style={{
              width: '44px',
              height: '44px',
              borderRadius: '12px',
              background: 'rgba(56, 189, 248, 0.15)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              color: '#38bdf8',
            }}
          >
            <Video size={22} />
          </div>
          <div>
            <h1 style={{ fontSize: '20px', fontWeight: 700 }}>MED-04 Telehealth</h1>
            <p style={{ fontSize: '13px', color: '#94a3b8' }}>
              Phase 1 — Low-Latency 2-Machine WebRTC Bridge
            </p>
          </div>
        </div>

        <label style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
          <span style={{ fontSize: '13px', fontWeight: 600, color: '#cbd5e1' }}>
            Consultation Room ID
          </span>
          <input
            type="text"
            value={roomId}
            onChange={(e) => setRoomId(e.target.value)}
            placeholder="room-01"
            style={{
              padding: '11px 14px',
              borderRadius: '10px',
              border: '1px solid rgba(148, 163, 184, 0.3)',
              background: '#020617',
              color: '#f8fafc',
              fontSize: '15px',
            }}
          />
        </label>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '12px' }}>
          <button
            type="button"
            onClick={() => joinAs('patient')}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '8px',
              padding: '16px 12px',
              borderRadius: '12px',
              border: '1px solid rgba(56, 189, 248, 0.35)',
              background: 'rgba(56, 189, 248, 0.12)',
              color: '#f8fafc',
              fontWeight: 600,
            }}
          >
            <User size={22} color="#38bdf8" />
            Join as Patient
          </button>

          <button
            type="button"
            onClick={() => joinAs('doctor')}
            style={{
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '8px',
              padding: '16px 12px',
              borderRadius: '12px',
              border: '1px solid rgba(52, 211, 153, 0.35)',
              background: 'rgba(52, 211, 153, 0.12)',
              color: '#f8fafc',
              fontWeight: 600,
            }}
          >
            <Stethoscope size={22} color="#34d399" />
            Join as Doctor
          </button>
        </div>

        <button
          type="button"
          onClick={() => navigate('/record')}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            gap: '8px',
            padding: '10px 12px',
            borderRadius: '10px',
            border: '1px solid rgba(148, 163, 184, 0.25)',
            background: 'rgba(15, 23, 42, 0.75)',
            color: '#cbd5e1',
            fontSize: '13px',
            fontWeight: 600,
          }}
        >
          <Database size={15} /> Open Keypoint Dataset Recorder (/record)
        </button>

        <p style={{ fontSize: '12px', color: '#64748b', lineHeight: 1.5 }}>
          On a second laptop on the same Wi-Fi, open{' '}
          <code>https://&lt;macbook-local-ip&gt;:5173</code>, accept the local dev
          certificate, and join the same Room ID with the opposite role.
        </p>
      </section>
    </main>
  );
}

export function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/patient" element={<Patient />} />
        <Route path="/doctor" element={<Doctor />} />
        <Route path="/record" element={<Record />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
