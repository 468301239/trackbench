function outDir = exportMOTFormat(dataLog, config, opts)
%exportMOTFormat  Export a trackbench dataLog to MOT-friendly files.
%
%  Produces one directory that contains everything needed to evaluate
%  multi-object tracking / fusion algorithms offline:
%
%    <outDir>/
%      gt/
%        gt_world.csv           frame,time_s,track_id,platform_id,x,y,z,vx,vy,vz
%      det/
%        det_s<idx>_<TYPE>.csv  per-sensor detections (radar: 3D world NED;
%                                                      IR: [az_deg,el_deg] bearing-only)
%      assoc/
%        det2truth.csv          ground-truth association for every detection
%                                (truth_id = PlatformID, -1 = false alarm/clutter)
%      seqinfo.json             scenario metadata (sensors, targets, degradation)
%      raw_dataLog.mat          original MATLAB struct (fallback / debugging)
%
%  INPUTS
%    dataLog : struct from trackbench.detections.runDetections
%              Required fields: Time (1xN), Truth (MxN struct), Detections (1xN cell),
%              SensorCoverage (1xK struct).
%    config  : config struct from trackbench.config.loadRunFile (for metadata).
%    opts    : (optional) struct with fields:
%                .outRoot   - parent directory (default: <root>/mot_output)
%                .runName   - subdirectory name (default: timestamp)
%
%  OUTPUT
%    outDir  : absolute path to the created directory.
%
%  DETECTION SCHEMA (CSV per sensor)
%    frame      1-based scan index
%    time_s     simulation time (seconds)
%    sensor_id  integer SensorIndex (matches SensorCoverage.sensorIndex)
%    m1,m2,m3   raw measurement components
%                  radar → [x, y, z] in NED world frame, meters
%                  IR    → [az_deg, el_deg, NaN] in sensor frame (bearing-only)
%    n_dim      actual dimensionality (3 for radar, 2 for IR)
%    noise_11,22,33    diagonal of MeasurementNoise (world for radar, ang² for IR)
%    sensor_x,y,z      sensor position at this scan (NED, meters) — for bearing
%                      reconstruction with IR measurements
%    truth_id   PlatformID of true target (-1 = false alarm/clutter, or the
%               det couldn't be matched to any TargetIndex)
%
%  GROUND-TRUTH SCHEMA (gt_world.csv)
%    frame,time_s,track_id,platform_id,x,y,z,vx,vy,vz
%    track_id == platform_id for convenience (1:1). Positions in NED meters.
%
%  See also: trackbench.detections.runDetections, generateMOTData

    arguments
        dataLog (1,1) struct
        config (1,1) struct
        opts.outRoot (1,1) string = ""
        opts.runName (1,1) string = ""
    end

    %% ── Resolve output directory ─────────────────────────────────────
    if strlength(opts.outRoot) == 0
        % default to <project_root>/mot_output/
        thisFile = mfilename('fullpath');
        projectRoot = fileparts(fileparts(fileparts(fileparts(thisFile))));
        opts.outRoot = string(fullfile(projectRoot, 'mot_output'));
    end
    if strlength(opts.runName) == 0
        opts.runName = "scn_" + string(datetime('now','Format','yyyyMMdd_HHmmss'));
    end
    outDir = char(fullfile(opts.outRoot, opts.runName));

    if ~exist(outDir, 'dir'); mkdir(outDir); end
    gtDir    = fullfile(outDir, 'gt');    if ~exist(gtDir,'dir'); mkdir(gtDir); end
    detDir   = fullfile(outDir, 'det');   if ~exist(detDir,'dir'); mkdir(detDir); end
    assocDir = fullfile(outDir, 'assoc'); if ~exist(assocDir,'dir'); mkdir(assocDir); end

    fprintf('[MOT EXPORT] Output → %s\n', outDir);

    nScans = numel(dataLog.Time);

    %% ── Index sensor metadata by SensorIndex ─────────────────────────
    sensorById = buildSensorMap(dataLog);

    %% ── Ground truth export ──────────────────────────────────────────
    gtRows = [];   % [frame, time_s, track_id, platform_id, x, y, z, vx, vy, vz]
    for i = 1:nScans
        tNow = dataLog.Time(i);
        targets = dataLog.Truth(:, i);
        for k = 1:numel(targets)
            tp = targets(k);
            pos = reshape(tp.Position, 1, 3);
            if isfield(tp, 'Velocity') && ~isempty(tp.Velocity)
                vel = reshape(tp.Velocity, 1, 3);
            else
                vel = [0 0 0];
            end
            plat = k;
            if isfield(tp, 'PlatformID') && ~isempty(tp.PlatformID)
                plat = double(tp.PlatformID);
            end
            % track_id mirrors platform_id (deterministic 1:1)
            gtRows(end+1, :) = [i, tNow, plat, plat, pos, vel]; %#ok<AGROW>
        end
    end

    gtTable = array2table(gtRows, 'VariableNames', ...
        {'frame','time_s','track_id','platform_id','x','y','z','vx','vy','vz'});
    writetable(gtTable, fullfile(gtDir, 'gt_world.csv'));
    fprintf('[MOT EXPORT]   gt: %d rows across %d frames\n', height(gtTable), nScans);

    %% ── Per-sensor detections + association ──────────────────────────
    % Accumulate per-sensor rows, then dump each to its own CSV.
    perSensorRows = containers.Map('KeyType','int32','ValueType','any');
    assocRows = [];   % [frame, time_s, sensor_id, det_idx_in_frame, truth_id]

    for i = 1:nScans
        tNow = dataLog.Time(i);
        dets = dataLog.Detections{i};
        if isempty(dets); continue; end
        if ~iscell(dets); dets = num2cell(dets); end

        for d = 1:numel(dets)
            det = dets{d};
            sidx = int32(0);
            try sidx = int32(det.SensorIndex); catch; end

            si = getSensorInfo(sensorById, sidx);
            sensorType = si.type;  % 'radar' | 'ir' | 'unknown'

            [m1, m2, m3, nDim, n11, n22, n33, sx, sy, sz] = ...
                extractMeasurement(det, si);

            truthID = extractTruthID(det);   % -1 if clutter/false alarm

            row = [i, tNow, double(sidx), m1, m2, m3, nDim, ...
                   n11, n22, n33, sx, sy, sz, truthID];

            if ~isKey(perSensorRows, sidx)
                perSensorRows(sidx) = row;
            else
                perSensorRows(sidx) = [perSensorRows(sidx); row];
            end

            assocRows(end+1, :) = [i, tNow, double(sidx), d, truthID]; %#ok<AGROW>
        end
    end

    detVarNames = {'frame','time_s','sensor_id','m1','m2','m3','n_dim', ...
                   'noise_11','noise_22','noise_33', ...
                   'sensor_x','sensor_y','sensor_z','truth_id'};

    totalDets = 0;
    keys = cell2mat(perSensorRows.keys);
    for kk = 1:numel(keys)
        sidx = keys(kk);
        rows = perSensorRows(sidx);
        si = getSensorInfo(sensorById, sidx);
        typeTag = upper(si.label);
        typeTag = regexprep(typeTag, '[^A-Z0-9]+', '_');
        if isempty(typeTag); typeTag = 'UNKNOWN'; end
        fname = sprintf('det_s%d_%s.csv', sidx, typeTag);
        t = array2table(rows, 'VariableNames', detVarNames);
        writetable(t, fullfile(detDir, fname));
        totalDets = totalDets + height(t);
        fprintf('[MOT EXPORT]   det s%d (%s): %d rows\n', sidx, typeTag, height(t));
    end

    if isempty(assocRows)
        assocRows = zeros(0, 5);
    end
    assocTable = array2table(assocRows, 'VariableNames', ...
        {'frame','time_s','sensor_id','det_idx','truth_id'});
    writetable(assocTable, fullfile(assocDir, 'det2truth.csv'));
    fprintf('[MOT EXPORT]   assoc: %d rows (total detections=%d)\n', ...
            height(assocTable), totalDets);

    %% ── Sequence metadata ────────────────────────────────────────────
    seqinfo = buildSeqInfo(dataLog, config, sensorById, nScans, ...
                           height(gtTable), totalDets);
    fid = fopen(fullfile(outDir, 'seqinfo.json'), 'w');
    fwrite(fid, jsonencode(seqinfo, 'PrettyPrint', true));
    fclose(fid);

    %% ── Raw dataLog (tiny insurance policy) ──────────────────────────
    try
        rawPath = fullfile(outDir, 'raw_dataLog.mat');
        save(rawPath, 'dataLog', '-v7.3'); %#ok<USENS>
    catch ME
        warning('exportMOTFormat:rawSaveFailed', ...
            'Could not save raw_dataLog.mat: %s', ME.message);
    end

    fprintf('[MOT EXPORT] Done.\n');
end


%% ========================================================================
%                            LOCAL HELPERS
%% ========================================================================
function map = buildSensorMap(dataLog)
%buildSensorMap  Index SensorCoverage by integer sensor index.
    map = containers.Map('KeyType','int32','ValueType','any');
    if ~isfield(dataLog, 'SensorCoverage') || isempty(dataLog.SensorCoverage)
        return;
    end
    covArr = dataLog.SensorCoverage;
    for k = 1:numel(covArr)
        cov = covArr(k);
        si = struct();
        si.sensorIndex = int32(cov.sensorIndex);
        si.isRadar = logical(getOr(cov,'isRadar',false));
        si.isIR    = logical(getOr(cov,'isIR',false));
        si.isMSSR  = logical(getOr(cov,'isMSSR',false));
        si.position = getOr(cov,'position',[0 0 0]);
        si.label    = char(getOr(cov,'label',"unknown"));
        if si.isIR
            si.type = 'ir';
        elseif si.isRadar || si.isMSSR
            si.type = 'radar';
        else
            si.type = 'unknown';
        end
        map(si.sensorIndex) = si;
    end
end

function si = getSensorInfo(map, sidx)
    if isKey(map, sidx)
        si = map(sidx);
    else
        si = struct('sensorIndex', sidx, 'isRadar', true, 'isIR', false, ...
                    'isMSSR', false, 'position', [0 0 0], ...
                    'label', sprintf('sensor_%d', sidx), 'type', 'radar');
    end
end

function [m1, m2, m3, nDim, n11, n22, n33, sx, sy, sz] = extractMeasurement(det, si)
%extractMeasurement  Pull measurement + noise + sensor position for CSV.
%   Radar detections have 3D Measurement ([x;y;z] in scenario/NED frame).
%   IR detections have 2D Measurement ([az;el] in sensor frame) — we store
%   m3 = NaN and nDim = 2. Sensor position is copied from SensorCoverage so
%   a consumer can reconstruct bearing rays.
    m = reshape(det.Measurement, [], 1);
    switch si.type
        case 'ir'
            nDim = numel(m);
            if nDim >= 2
                m1 = m(1); m2 = m(2); m3 = NaN;
                nDim = 2;
            else
                m1 = NaN; m2 = NaN; m3 = NaN; nDim = 0;
            end
        otherwise
            nDim = numel(m);
            if nDim >= 3
                m1 = m(1); m2 = m(2); m3 = m(3);
                nDim = 3;
            elseif nDim == 2
                m1 = m(1); m2 = m(2); m3 = NaN;
            else
                m1 = NaN; m2 = NaN; m3 = NaN;
            end
    end

    n11 = NaN; n22 = NaN; n33 = NaN;
    try
        R = det.MeasurementNoise;
        if isscalar(R)
            n11 = R;
        else
            if size(R,1) >= 1; n11 = R(1,1); end
            if size(R,1) >= 2; n22 = R(2,2); end
            if size(R,1) >= 3; n33 = R(3,3); end
        end
    catch
    end

    pos = si.position(:)';
    if numel(pos) < 3; pos = [pos, zeros(1, 3-numel(pos))]; end
    sx = pos(1); sy = pos(2); sz = pos(3);
end

function truthID = extractTruthID(det)
%extractTruthID  TargetIndex from ObjectAttributes, or -1 for clutter/FA.
    truthID = -1;
    try
        attrs = det.ObjectAttributes;
        if iscell(attrs) && ~isempty(attrs)
            attr = attrs{1};
        elseif isstruct(attrs)
            attr = attrs(1);
        else
            return;
        end
        if isstruct(attr) && isfield(attr, 'TargetIndex')
            ti = double(attr.TargetIndex);
            if isfinite(ti) && ti > 0
                truthID = ti;
            end
        end
    catch
    end
end

function s = buildSeqInfo(dataLog, config, sensorById, nScans, nGT, nDet)
    s = struct();
    s.name = config.run_name;
    s.num_scans = nScans;
    if nScans >= 2
        s.duration_s = dataLog.Time(end) - dataLog.Time(1);
        s.mean_dt_s  = mean(diff(dataLog.Time));
    else
        s.duration_s = 0;
        s.mean_dt_s  = 0;
    end
    s.coord_frame = 'NED (x=north, y=east, z=down, meters)';
    s.num_ground_truth_rows = nGT;
    s.num_detection_rows    = nDet;

    % Sensors
    s.sensors = [];
    keys = cell2mat(sensorById.keys);
    for kk = 1:numel(keys)
        si = sensorById(keys(kk));
        entry = struct();
        entry.sensor_id = double(si.sensorIndex);
        entry.type      = si.type;
        entry.label     = si.label;
        entry.position_ned = si.position(:)';
        entry.is_radar  = si.isRadar;
        entry.is_ir     = si.isIR;
        entry.is_mssr   = si.isMSSR;
        if isempty(s.sensors); s.sensors = entry; else; s.sensors(end+1) = entry; end %#ok<AGROW>
    end

    % Target summary (first-scan truth snapshot)
    s.targets = [];
    if nScans >= 1 && ~isempty(dataLog.Truth)
        firstCol = dataLog.Truth(:, 1);
        for k = 1:numel(firstCol)
            tp = firstCol(k);
            ent = struct();
            ent.track_id = getOr(tp,'PlatformID',k);
            ent.platform_id = ent.track_id;
            ent.initial_position_ned = reshape(getOr(tp,'Position',[0 0 0]), 1, 3);
            if isempty(s.targets); s.targets = ent; else; s.targets(end+1) = ent; end %#ok<AGROW>
        end
    end

    % Degradation snapshot
    try
        s.degradation = config.degradation;
    catch
        s.degradation = struct();
    end
    try
        s.environment = config.environment;
    catch
        s.environment = struct();
    end
end

function v = getOr(s, f, dflt)
    if isstruct(s) && isfield(s, f) && ~isempty(s.(f))
        v = s.(f);
    elseif isobject(s) && isprop(s, f)
        try v = s.(f); catch; v = dflt; end
        if isempty(v); v = dflt; end
    else
        v = dflt;
    end
end
