import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FileCheck2,
  History,
  Image as ImageIcon,
  Layers,
  Moon,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Sun,
  Trash2,
  Upload,
  X,
  ZoomIn,
} from 'lucide-react';
import { api } from './api';
import type {
  AlertItem,
  DashboardStats,
  DemoSample,
  DetectionRecord,
  DetectorSettings,
  EvalReport,
  HealthInfo,
  ReviewLog,
} from './types';

type TabKey = 'detect' | 'history' | 'settings';
type ThemeMode = 'dark' | 'light';

const REVIEW_STATUS_META: Record<
  AlertItem['review_status'],
  { label: string; cls: string }
> = {
  pending: { label: '待人工复核', cls: 'badge-warn' },
  confirmed: { label: '已确认提示', cls: 'badge-warn' },
  false_positive: { label: '已标记误报', cls: 'badge-ok' },
  handled: { label: '已处置归档', cls: 'badge-info' },
  auto_filtered: { label: '已拦截过滤', cls: 'badge-ok' },
};

export default function App() {
  const [theme, setTheme] = useState<ThemeMode>(() => {
    const saved = localStorage.getItem('saig06_theme');
    return saved === 'light' || saved === 'dark' ? saved : 'dark';
  });
  const [activeTab, setActiveTab] = useState<TabKey>('detect');

  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [stats, setStats] = useState<DashboardStats | null>(null);
  const [samples, setSamples] = useState<DemoSample[]>([]);
  const [sampleGroupFilter, setSampleGroupFilter] = useState<'all' | 'positive' | 'negative'>('all');

  const [current, setCurrent] = useState<DetectionRecord | null>(null);
  const [showOriginal, setShowOriginal] = useState(false);
  const [batchResults, setBatchResults] = useState<DetectionRecord[]>([]);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [noteDrafts, setNoteDrafts] = useState<Record<number, string>>({});
  const [reviewSavingId, setReviewSavingId] = useState<number | null>(null);
  const [zoomModal, setZoomModal] = useState<{ url: string; title: string; subtitle: string } | null>(
    null
  );

  // History tab
  const [historyFilter, setHistoryFilter] = useState<'all' | 'alert' | 'suppressed' | 'pending'>('all');
  const [historyItems, setHistoryItems] = useState<DetectionRecord[]>([]);
  const [reviewLogs, setReviewLogs] = useState<ReviewLog[]>([]);

  // Settings & Eval tab
  const [settings, setSettings] = useState<DetectorSettings | null>(null);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [settingsSavedTip, setSettingsSavedTip] = useState(false);

  const singleInputRef = useRef<HTMLInputElement | null>(null);
  const batchInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('saig06_theme', theme);
  }, [theme]);

  const refreshMeta = useCallback(async () => {
    try {
      const [h, st, smp, cfg, rep] = await Promise.all([
        api.getHealth(),
        api.getStats(),
        api.getSamples(),
        api.getSettings(),
        api.getEvalReport(),
      ]);
      setHealth(h);
      setStats(st);
      setSamples(smp.samples);
      setSettings(cfg);
      setEvalReport(rep);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '无法连接后端服务');
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      const [hist, logs] = await Promise.all([
        api.listDetections(historyFilter, 50),
        api.getReviewLogs(30),
      ]);
      setHistoryItems(hist.items);
      setReviewLogs(logs.items);
    } catch {
      // ignore transient error
    }
  }, [historyFilter]);

  useEffect(() => {
    refreshMeta();
  }, [refreshMeta]);

  useEffect(() => {
    refreshHistory();
  }, [refreshHistory]);

  const selectDetectionById = async (id: number) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const detail = await api.getDetection(id);
      setCurrent(detail);
      setShowOriginal(false);
      setActiveTab('detect');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '加载记录失败');
    } finally {
      setLoading(false);
    }
  };

  const handleSingleUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setLoading(true);
    setErrorMsg(null);
    setBatchResults([]);
    try {
      const rec = await api.detectSingle(files[0]);
      setCurrent(rec);
      setShowOriginal(false);
      await Promise.all([refreshMeta(), refreshHistory()]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '单图检测失败');
    } finally {
      setLoading(false);
      if (singleInputRef.current) singleInputRef.current.value = '';
    }
  };

  const handleBatchUpload = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await api.detectBatch(Array.from(files));
      setBatchResults(res.results);
      if (res.results.length > 0) {
        setCurrent(res.results[0]);
        setShowOriginal(false);
      }
      await Promise.all([refreshMeta(), refreshHistory()]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '批量检测失败');
    } finally {
      setLoading(false);
      if (batchInputRef.current) batchInputRef.current.value = '';
    }
  };

  const handleSampleClick = async (sampleId: string) => {
    setLoading(true);
    setErrorMsg(null);
    setBatchResults([]);
    try {
      const rec = await api.detectSample(sampleId);
      setCurrent(rec);
      setShowOriginal(false);
      await Promise.all([refreshMeta(), refreshHistory()]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '示例推理失败');
    } finally {
      setLoading(false);
    }
  };

  const handleReviewAction = async (
    alertItem: AlertItem,
    status: 'confirmed' | 'false_positive' | 'handled'
  ) => {
    setReviewSavingId(alertItem.id);
    setErrorMsg(null);
    try {
      const note = noteDrafts[alertItem.id] ?? alertItem.review_note ?? '';
      await api.reviewAlert(alertItem.id, status, note);
      if (current) {
        const refreshed = await api.getDetection(current.id);
        setCurrent(refreshed);
      }
      await Promise.all([refreshMeta(), refreshHistory()]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '提交人工复核失败');
    } finally {
      setReviewSavingId(null);
    }
  };

  const handleDeleteRecord = async (e: React.MouseEvent, id: number) => {
    e.stopPropagation();
    try {
      await api.deleteDetection(id);
      if (current?.id === id) setCurrent(null);
      await Promise.all([refreshMeta(), refreshHistory()]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '删除失败');
    }
  };

  const handleSaveSettings = async () => {
    if (!settings) return;
    try {
      const updated = await api.updateSettings(settings);
      setSettings(updated);
      setSettingsSavedTip(true);
      setTimeout(() => setSettingsSavedTip(false), 2000);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : '保存配置失败');
    }
  };

  const filteredSamples = samples.filter((s) => {
    if (sampleGroupFilter === 'positive') return s.expected_alert;
    if (sampleGroupFilter === 'negative') return !s.expected_alert;
    return true;
  });

  return (
    <div className="app-shell">
      {/* Top Header */}
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon">
              <ShieldAlert size={22} />
            </div>
            <div style={{ minWidth: 0 }}>
              <h1 className="brand-title">管制刀具类物品识别与人工复核平台</h1>
              <div className="brand-sub">SAIG #06 · T01 公共安全视觉 AI · 本地离线两阶段复核</div>
            </div>
          </div>

          <div className="topbar-actions">
            <div className="status-pill" title="100% 本地离线运行，无云端上传">
              <span className="status-dot" />
              {health?.model_loaded ? '本地离线就绪 · YOLOv11n + OpenCLIP' : '模型初始化中...'}
            </div>
            <button
              type="button"
              className="theme-btn"
              onClick={() => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))}
              aria-label="切换明暗主题"
            >
              {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
              <span>{theme === 'dark' ? '浅色模式' : '深色模式'}</span>
            </button>
          </div>
        </div>
      </header>

      {/* Compliance Strip */}
      <div className="compliance-strip">
        <div className="compliance-inner">
          <ShieldCheck size={15} style={{ flexShrink: 0, color: 'var(--primary)' }} />
          <span>
            <strong>合规声明：</strong>
            本系统完全本地离线运行，<strong>不做人脸识别与身份比对</strong>；所有识别结果仅以“提示”形式输出并附局部放大图，
            <strong>进入人工复核闭环</strong>，不自动定性、不自动处置。
          </span>
        </div>
      </div>

      {/* Main Content */}
      <main className="main-content">
        {errorMsg && (
          <div
            className="alert-card"
            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}
          >
            <span>{errorMsg}</span>
            <button className="btn btn-sm" onClick={() => setErrorMsg(null)}>
              关闭
            </button>
          </div>
        )}

        {/* KPI Cards */}
        <section className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">
              <span>累计检测图片</span>
              <ImageIcon size={15} />
            </div>
            <div className="kpi-value">{stats?.total_scans ?? 0}</div>
            <div className="kpi-sub">SQLite 持久化存储</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>刀类提示 / 待复核</span>
              <AlertTriangle size={15} style={{ color: 'var(--danger)' }} />
            </div>
            <div className="kpi-value">
              {stats?.total_alerts ?? 0}
              <span style={{ fontSize: 14, color: 'var(--danger)', marginLeft: 6 }}>
                ({stats?.pending_reviews ?? 0} 待复核)
              </span>
            </div>
            <div className="kpi-sub">
              已确认 {stats?.confirmed_reviews ?? 0} · 误报 {stats?.false_positive_reviews ?? 0} · 已处置{' '}
              {stats?.handled_reviews ?? 0}
            </div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>长条物误报拦截</span>
              <ShieldCheck size={15} style={{ color: 'var(--success)' }} />
            </div>
            <div className="kpi-value" style={{ color: 'var(--success)' }}>
              {stats?.total_suppressed ?? 0}
            </div>
            <div className="kpi-sub">雨伞 / 自拍杆 / 长面包 / 折扇等</div>
          </div>

          <div className="kpi-card">
            <div className="kpi-label">
              <span>单张平均耗时 (CPU)</span>
              <Clock size={15} style={{ color: 'var(--info)' }} />
            </div>
            <div className="kpi-value">
              {stats?.avg_inference_ms ? `${stats.avg_inference_ms} ms` : '--'}
            </div>
            <div className="kpi-sub">验收指标 ≤ 1000 ms (1 秒)</div>
          </div>
        </section>

        {/* Navigation Tabs */}
        <nav className="tabs-bar">
          <button
            className={`tab-btn ${activeTab === 'detect' ? 'active' : ''}`}
            onClick={() => setActiveTab('detect')}
          >
            <Upload size={16} />
            图片检测与局部复核
          </button>
          <button
            className={`tab-btn ${activeTab === 'history' ? 'active' : ''}`}
            onClick={() => setActiveTab('history')}
          >
            <History size={16} />
            检测历史与复核日志
          </button>
          <button
            className={`tab-btn ${activeTab === 'settings' ? 'active' : ''}`}
            onClick={() => setActiveTab('settings')}
          >
            <Sliders size={16} />
            自测指标与阈值配置
          </button>
        </nav>

        {/* TAB 1: DETECT & REVIEW */}
        {activeTab === 'detect' && (
          <>
            <div className="controls-grid">
              {/* Upload panel */}
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    <Upload size={16} /> 上传图片检测
                  </h2>
                </div>
                <div className="upload-box">
                  <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
                    支持单图快速检测或批量图片队列（JPG / PNG / WEBP），完全本地 CPU 离线推理
                  </div>
                  <div className="btn-row">
                    <button
                      type="button"
                      className="btn btn-primary"
                      disabled={loading}
                      onClick={() => singleInputRef.current?.click()}
                    >
                      <ImageIcon size={15} />
                      单张图片上传
                    </button>
                    <button
                      type="button"
                      className="btn"
                      disabled={loading}
                      onClick={() => batchInputRef.current?.click()}
                    >
                      <Layers size={15} />
                      批量图片检测
                    </button>
                  </div>
                  <input
                    ref={singleInputRef}
                    type="file"
                    accept="image/*"
                    style={{ display: 'none' }}
                    onChange={(e) => handleSingleUpload(e.target.files)}
                  />
                  <input
                    ref={batchInputRef}
                    type="file"
                    accept="image/*"
                    multiple
                    style={{ display: 'none' }}
                    onChange={(e) => handleBatchUpload(e.target.files)}
                  />
                </div>
              </div>

              {/* Live Sample Switcher */}
              <div className="card" style={{ minWidth: 0 }}>
                <div className="card-header">
                  <h2 className="card-title">
                    <RefreshCw size={16} /> 现场换图演示（合规开源素材）
                  </h2>
                  <div className="sample-filter-row">
                    <button
                      className={`chip ${sampleGroupFilter === 'all' ? 'active' : ''}`}
                      onClick={() => setSampleGroupFilter('all')}
                    >
                      全部 ({samples.length})
                    </button>
                    <button
                      className={`chip ${sampleGroupFilter === 'positive' ? 'active' : ''}`}
                      onClick={() => setSampleGroupFilter('positive')}
                    >
                      道具刀具正样本
                    </button>
                    <button
                      className={`chip ${sampleGroupFilter === 'negative' ? 'active' : ''}`}
                      onClick={() => setSampleGroupFilter('negative')}
                    >
                      长条物误报控制
                    </button>
                  </div>
                </div>
                <div className="samples-strip">
                  {filteredSamples.map((s) => (
                    <button
                      key={s.id}
                      type="button"
                      className="sample-item"
                      disabled={loading}
                      onClick={() => handleSampleClick(s.id)}
                      title={`点击立即检测：${s.title}`}
                    >
                      <img src={s.image_url} alt={s.title} className="sample-thumb" loading="lazy" />
                      <div className="sample-meta">
                        <div className="sample-name">{s.title}</div>
                        <span className={`sample-tag ${s.expected_alert ? 'pos' : 'neg'}`}>
                          {s.expected_alert ? '刀类露出' : '易误报长条物'}
                        </span>
                      </div>
                    </button>
                  ))}
                  {filteredSamples.length === 0 && (
                    <div className="empty-state" style={{ padding: 16 }}>
                      暂无示例图片
                    </div>
                  )}
                </div>
              </div>
            </div>

            {/* Batch strip when batch detection ran */}
            {batchResults.length > 0 && (
              <div className="batch-bar">
                <div
                  style={{
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    flexWrap: 'wrap',
                    gap: 8,
                    fontSize: 13,
                    fontWeight: 600,
                  }}
                >
                  <span>
                    批量检测完成：共 {batchResults.length} 张 · 触发提示{' '}
                    {batchResults.reduce((acc, r) => acc + r.alert_count, 0)} 处 · 拦截长条物{' '}
                    {batchResults.reduce((acc, r) => acc + r.suppressed_count, 0)} 处
                  </span>
                  <button className="btn btn-sm" onClick={() => setBatchResults([])}>
                    收起批量栏
                  </button>
                </div>
                <div className="batch-thumbs">
                  {batchResults.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      className={`batch-thumb-btn ${current?.id === item.id ? 'active' : ''}`}
                      onClick={() => setCurrent(item)}
                    >
                      <img src={item.annotated_url} alt={item.filename} />
                      <div className="sample-name" style={{ marginTop: 4 }}>
                        {item.filename}
                      </div>
                      <div style={{ fontSize: 10.5, color: 'var(--text-secondary)' }}>
                        {item.alert_count > 0
                          ? `提示 ${item.alert_count} 处`
                          : item.suppressed_count > 0
                            ? `已拦截 ${item.suppressed_count}`
                            : '未见异常'}
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Main Inspector */}
            <div className="inspector-grid">
              {/* Left: Annotated / Original Image */}
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    <ImageIcon size={16} />
                    {current ? current.filename : '检测结果视图'}
                  </h2>
                  {current && (
                    <div className="btn-row">
                      <button
                        className={`btn btn-sm ${!showOriginal ? 'btn-primary' : ''}`}
                        onClick={() => setShowOriginal(false)}
                      >
                        标注结果图
                      </button>
                      <button
                        className={`btn btn-sm ${showOriginal ? 'btn-primary' : ''}`}
                        onClick={() => setShowOriginal(true)}
                      >
                        原始图片
                      </button>
                    </div>
                  )}
                </div>

                <div className="stage-wrap">
                  {loading ? (
                    <div className="empty-state">正在本地离线执行两阶段识别与语义复核...</div>
                  ) : current ? (
                    <img
                      src={showOriginal ? current.image_url : current.annotated_url}
                      alt={current.filename}
                      className="stage-img"
                    />
                  ) : (
                    <div className="empty-state">
                      请上传单张/批量图片，或点击上方「现场换图演示」中的素材立即体验离线识别。
                    </div>
                  )}
                </div>

                {current && (
                  <div className="meta-strip">
                    <span>
                      推理耗时：<strong>{current.inference_ms} ms</strong>
                    </span>
                    <span>
                      分辨率：{current.width} × {current.height}
                    </span>
                    <span>记录编号：#{current.id}</span>
                    <span>时间：{current.created_at}</span>
                  </div>
                )}
              </div>

              {/* Right: Alerts + Crop Zoom + Human Review + Suppressed Confusers */}
              <div className="card">
                <div className="card-header">
                  <h2 className="card-title">
                    <FileCheck2 size={16} /> 局部放大提示与人工复核
                  </h2>
                  {current && (
                    <span
                      className={`badge ${
                        current.alert_count > 0 ? 'badge-warn' : 'badge-ok'
                      }`}
                    >
                      {current.alert_count > 0
                        ? `发现 ${current.alert_count} 处待复核提示`
                        : current.suppressed_count > 0
                          ? `已拦截 ${current.suppressed_count} 处长条干扰物`
                          : '画面未发现疑似长刀类提示'}
                    </span>
                  )}
                </div>

                {!current ? (
                  <div className="empty-state">
                    检测完成后，此处将展示目标置信度、局部放大图（Crop Zoom）、误报拦截依据以及人工复核操作面板。
                  </div>
                ) : (
                  <div>
                    {/* Positive Alerts */}
                    {(current.alerts ?? []).map((item) => {
                      const statusMeta = REVIEW_STATUS_META[item.review_status];
                      return (
                        <div key={item.id} className="alert-card">
                          <div className="alert-top">
                            <button
                              type="button"
                              className="crop-zoom-btn"
                              onClick={() =>
                                setZoomModal({
                                  url: item.crop_url,
                                  title: `${item.label}（置信度 ${(item.confidence * 100).toFixed(1)}%）`,
                                  subtitle: item.reason,
                                })
                              }
                              title="点击查看高清局部放大图"
                            >
                              <img src={item.crop_url} alt="局部放大图" />
                              <span className="zoom-badge">
                                <ZoomIn size={10} style={{ verticalAlign: 'middle' }} /> 放大
                              </span>
                            </button>

                            <div className="alert-info">
                              <div
                                style={{
                                  display: 'flex',
                                  alignItems: 'center',
                                  justifyContent: 'space-between',
                                  gap: 6,
                                  flexWrap: 'wrap',
                                }}
                              >
                                <strong style={{ fontSize: 13.5 }}>{item.label}</strong>
                                <span className={`badge ${statusMeta.cls}`}>
                                  {statusMeta.label}
                                </span>
                              </div>

                              <div className="score-bars">
                                <span>
                                  综合置信度：<strong>{(item.confidence * 100).toFixed(1)}%</strong>
                                </span>
                                <span>
                                  细分类别：<strong>{item.category}</strong>
                                </span>
                                <span>CLIP 刀刃分：{(item.clip_blade_score * 100).toFixed(1)}%</span>
                                <span>
                                  长宽比：{item.aspect_ratio} ·{' '}
                                  {item.near_person ? '邻近人员手持区' : '独立/包袋露出'}
                                </span>
                              </div>
                              <p className="reason-text">{item.reason}</p>
                            </div>
                          </div>

                          {/* Human Review Loop */}
                          <div className="review-box">
                            <input
                              type="text"
                              className="review-input"
                              placeholder="填写人工复核备注（例如：现场核实为道具厨刀 / 确认非危险品）..."
                              value={noteDrafts[item.id] ?? item.review_note ?? ''}
                              onChange={(e) =>
                                setNoteDrafts((prev) => ({ ...prev, [item.id]: e.target.value }))
                              }
                            />
                            <div className="review-actions">
                              <button
                                type="button"
                                className="btn btn-sm btn-danger"
                                disabled={reviewSavingId === item.id}
                                onClick={() => handleReviewAction(item, 'confirmed')}
                              >
                                <AlertTriangle size={13} /> 确认提示
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-success"
                                disabled={reviewSavingId === item.id}
                                onClick={() => handleReviewAction(item, 'false_positive')}
                              >
                                <CheckCircle2 size={13} /> 标记误报
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm btn-primary"
                                disabled={reviewSavingId === item.id}
                                onClick={() => handleReviewAction(item, 'handled')}
                              >
                                <FileCheck2 size={13} /> 已处置
                              </button>
                            </div>
                            {item.reviewed_at && (
                              <div style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                                最近复核时间：{item.reviewed_at}
                                {item.review_note ? ` · 备注：${item.review_note}` : ''}
                              </div>
                            )}
                          </div>
                        </div>
                      );
                    })}

                    {/* Suppressed Confusers */}
                    {(current.suppressed ?? []).length > 0 && (
                      <div style={{ marginTop: 12 }}>
                        <div
                          style={{
                            fontSize: 12.5,
                            fontWeight: 700,
                            color: 'var(--success)',
                            marginBottom: 8,
                          }}
                        >
                          长条物误报精准控制（已自动过滤，未触发刀具提示）
                        </div>
                        {(current.suppressed ?? []).map((item) => (
                          <div key={item.id} className="suppressed-card">
                            <div className="alert-top">
                              <button
                                type="button"
                                className="crop-zoom-btn"
                                onClick={() =>
                                  setZoomModal({
                                    url: item.crop_url,
                                    title: item.label,
                                    subtitle: item.reason,
                                  })
                                }
                              >
                                <img src={item.crop_url} alt="拦截局部图" />
                                <span className="zoom-badge">局部</span>
                              </button>
                              <div className="alert-info">
                                <div
                                  style={{
                                    display: 'flex',
                                    justifyContent: 'space-between',
                                    gap: 6,
                                    flexWrap: 'wrap',
                                  }}
                                >
                                  <strong style={{ fontSize: 13 }}>{item.label}</strong>
                                  <span className="badge badge-ok">
                                    干扰置信 {(item.confidence * 100).toFixed(1)}%
                                  </span>
                                </div>
                                <p className="reason-text">{item.reason}</p>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>
                    )}

                    {(current.alerts ?? []).length === 0 &&
                      (current.suppressed ?? []).length === 0 && (
                        <div className="empty-state">
                          <CheckCircle2
                            size={30}
                            style={{ color: 'var(--success)', marginBottom: 8 }}
                          />
                          <div>当前画面未检出疑似长刀类物品，也无高风险长条干扰目标。</div>
                        </div>
                      )}
                  </div>
                )}
              </div>
            </div>
          </>
        )}

        {/* TAB 2: HISTORY & REVIEW LOGS */}
        {activeTab === 'history' && (
          <div className="history-grid">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <History size={16} /> 历史检测记录（SQLite 持久化）
                </h2>
                <div className="sample-filter-row">
                  {(
                    [
                      ['all', '全部'],
                      ['alert', '含刀类提示'],
                      ['suppressed', '长条物已拦截'],
                      ['pending', '待人工复核'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      className={`chip ${historyFilter === key ? 'active' : ''}`}
                      onClick={() => setHistoryFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="history-list">
                {historyItems.map((rec) => (
                  <div
                    key={rec.id}
                    className="history-row"
                    onClick={() => selectDetectionById(rec.id)}
                  >
                    <img src={rec.annotated_url} alt={rec.filename} className="history-thumb" />
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div
                        style={{
                          fontWeight: 600,
                          fontSize: 13.5,
                          whiteSpace: 'nowrap',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                        }}
                      >
                        #{rec.id} · {rec.filename}
                      </div>
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 2 }}>
                        耗时 {rec.inference_ms} ms · {rec.created_at}
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                      {rec.alert_count > 0 ? (
                        <span className="badge badge-warn">提示 {rec.alert_count}</span>
                      ) : rec.suppressed_count > 0 ? (
                        <span className="badge badge-ok">拦截 {rec.suppressed_count}</span>
                      ) : (
                        <span className="badge badge-info">无异常</span>
                      )}
                      <button
                        type="button"
                        className="btn btn-sm"
                        title="删除记录"
                        onClick={(e) => handleDeleteRecord(e, rec.id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                ))}
                {historyItems.length === 0 && (
                  <div className="empty-state">暂无符合筛选条件的历史记录。</div>
                )}
              </div>
            </div>

            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <FileCheck2 size={16} /> 人工复核审计日志
                </h2>
              </div>
              <div className="history-list">
                {reviewLogs.map((log) => (
                  <div
                    key={log.id}
                    className="eval-box"
                    style={{ cursor: 'pointer' }}
                    onClick={() => selectDetectionById(log.detection_id)}
                  >
                    <div
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        gap: 8,
                        fontSize: 12.5,
                        fontWeight: 600,
                      }}
                    >
                      <span>{log.filename}</span>
                      <span className="badge badge-info">
                        {REVIEW_STATUS_META[log.new_status as AlertItem['review_status']]?.label ??
                          log.new_status}
                      </span>
                    </div>
                    {log.note && (
                      <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginTop: 4 }}>
                        备注：{log.note}
                      </div>
                    )}
                    <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 4 }}>
                      {log.created_at} · 提示 ID #{log.alert_id}
                    </div>
                  </div>
                ))}
                {reviewLogs.length === 0 && (
                  <div className="empty-state">尚无人工复核操作记录。</div>
                )}
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: EVAL & SETTINGS */}
        {activeTab === 'settings' && (
          <div className="settings-grid">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <Sliders size={16} /> 检测与误报过滤阈值配置
                </h2>
                {settingsSavedTip && <span className="badge badge-ok">已持久化保存</span>}
              </div>

              {settings && (
                <div>
                  <div className="slider-row">
                    <label>
                      <span>刀具提示触发阈值 (CLIP 语义分)</span>
                      <span>{(settings.detection_threshold * 100).toFixed(0)}%</span>
                    </label>
                    <input
                      type="range"
                      min={0.35}
                      max={0.8}
                      step={0.01}
                      value={settings.detection_threshold}
                      onChange={(e) =>
                        setSettings({ ...settings, detection_threshold: Number(e.target.value) })
                      }
                    />
                  </div>

                  <div className="slider-row">
                    <label>
                      <span>刀刃 vs 长条干扰物边际差值</span>
                      <span>+{settings.clip_margin_threshold.toFixed(3)}</span>
                    </label>
                    <input
                      type="range"
                      min={-0.02}
                      max={0.1}
                      step={0.005}
                      value={settings.clip_margin_threshold}
                      onChange={(e) =>
                        setSettings({ ...settings, clip_margin_threshold: Number(e.target.value) })
                      }
                    />
                  </div>

                  <div className="slider-row">
                    <label>
                      <span>长条物拦截展示阈值</span>
                      <span>{(settings.suppress_confuser_threshold * 100).toFixed(0)}%</span>
                    </label>
                    <input
                      type="range"
                      min={0.2}
                      max={0.75}
                      step={0.01}
                      value={settings.suppress_confuser_threshold}
                      onChange={(e) =>
                        setSettings({
                          ...settings,
                          suppress_confuser_threshold: Number(e.target.value),
                        })
                      }
                    />
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8, margin: '14px 0' }}>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={settings.enable_geometry_filter}
                        onChange={(e) =>
                          setSettings({ ...settings, enable_geometry_filter: e.target.checked })
                        }
                      />
                      启用长宽比几何辅助特征加权
                    </label>
                    <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13 }}>
                      <input
                        type="checkbox"
                        checked={settings.enable_person_context}
                        onChange={(e) =>
                          setSettings({ ...settings, enable_person_context: e.target.checked })
                        }
                      />
                      启用人员手持邻近上下文辅助（不含人脸/身份识别）
                    </label>
                  </div>

                  <button type="button" className="btn btn-primary" onClick={handleSaveSettings}>
                    保存配置到 SQLite
                  </button>
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <ShieldCheck size={16} /> 离线自测验收指标 (evaluate.py)
                </h2>
              </div>

              {evalReport?.available && evalReport.summary ? (
                <>
                  <div className="eval-metrics">
                    <div className="eval-box">
                      <div className="kpi-label">道具刀具召回率</div>
                      <div className="kpi-value" style={{ fontSize: 20, color: 'var(--success)' }}>
                        {evalReport.summary.recall_pct}%
                      </div>
                      <div className="kpi-sub">
                        {evalReport.summary.positive_tp}/{evalReport.summary.positive_total} (要求 ≥ 80%)
                      </div>
                    </div>

                    <div className="eval-box">
                      <div className="kpi-label">长条物误报率</div>
                      <div className="kpi-value" style={{ fontSize: 20, color: 'var(--success)' }}>
                        {evalReport.summary.confuser_fpr_pct}%
                      </div>
                      <div className="kpi-sub">
                        {evalReport.summary.confuser_fp}/{evalReport.summary.confuser_total} (要求 ≤ 5%)
                      </div>
                    </div>

                    <div className="eval-box">
                      <div className="kpi-label">单张平均耗时</div>
                      <div className="kpi-value" style={{ fontSize: 20, color: 'var(--info)' }}>
                        {evalReport.summary.avg_inference_ms} ms
                      </div>
                      <div className="kpi-sub">
                        P95 {evalReport.summary.p95_inference_ms} ms (要求 ≤ 1000ms)
                      </div>
                    </div>
                  </div>

                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 8 }}>
                    <div>
                      <strong>精确率 / F1：</strong>
                      {evalReport.summary.precision_pct}% / {evalReport.summary.f1_pct}% · 样本总数{' '}
                      {evalReport.summary.total_images} 张
                    </div>
                    <div style={{ marginTop: 4 }}>
                      <strong>评估时间：</strong>
                      {evalReport.generated_at}
                    </div>
                  </div>

                  {evalReport.by_sub_category && (
                    <div style={{ marginTop: 12, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {Object.entries(evalReport.by_sub_category).map(([cat, v]) => (
                        <span key={cat} className="chip">
                          {cat}: {v.correct}/{v.total}
                        </span>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <div className="empty-state">
                  尚未生成自测评估报告，请运行 <code>python evaluate.py</code>。
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      {/* Crop Zoom Modal */}
      {zoomModal && (
        <div className="modal-backdrop" onClick={() => setZoomModal(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <h3 className="card-title">{zoomModal.title}</h3>
              <button className="btn btn-sm" onClick={() => setZoomModal(null)}>
                <X size={15} /> 关闭
              </button>
            </div>
            <img src={zoomModal.url} alt={zoomModal.title} className="modal-img" />
            <p className="reason-text" style={{ marginTop: 10 }}>
              {zoomModal.subtitle}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
