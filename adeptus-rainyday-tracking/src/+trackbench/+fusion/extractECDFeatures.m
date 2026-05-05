function [zeta, info] = extractECDFeatures(detPos, sensorPos, sensorKind, sensorMeta, env, target)
%extractECDFeatures  Build the ζ feature vector for the ECD module.
%
%  Returns the 10-dimensional feature vector ζ used in C²F-LMB equation (2.2):
%
%      ζ = [ R_slant_m, vRadial_mps, sigma_dbsm,
%            rain_mmhr, fog_density, snow_mmhr, ice_severity,
%            fc_Hz, el_deg, terrain_id ]
%
%  This vector is the input to BOTH the closed-form physics prior
%  (ecdPhysicsModel) and the residual MLP Δ_θ. Keeping both consumers on
%  the SAME feature schema is the core invariant — change one, change both.
%
%  USAGE
%    z = trackbench.fusion.extractECDFeatures(detPos, sensorPos, 'radar', ...
%                                             sensorMeta, env, target);
%    [pd, R] = trackbench.fusion.ecdPhysicsModel(z, 'radar');
%
%  INPUTS
%    detPos      : [x, y, z] target/detection NED position in METRES (1×3)
%    sensorPos   : [x, y, z] sensor mounted position NED in metres (1×3)
%    sensorKind  : 'radar' | 'ir'
%    sensorMeta  : struct with fields:
%                    .frequency_hz   center frequency (radar; IR ignored)
%                    .label          human-readable sensor label
%    env         : environment struct (config.environment merged with weather)
%                    .rain_rate_mmhr   (optional)
%                    .fog_density      (optional, "density proxy" 0–30)
%                    .snow_mmhr        (optional)
%                    .ice_severity     (optional, 0–30)
%                    .terrain_type     'water' | 'rural' | 'urban' | 'mountain' | 'desert'
%    target      : struct describing the target (truth-side; used for v_rad
%                  computation and RCS lookup). Optional fields:
%                    .Velocity         [vx, vy, vz] m/s NED
%                    .rcs_dbsm         scalar dBsm (default 0 if missing)
%
%  OUTPUTS
%    zeta : 1×10 row vector
%    info : struct exposing intermediate values for diagnostic logging
%
%  See also: trackbench.fusion.ecdPhysicsModel

    arguments
        detPos (1, 3) double {mustBeFinite}
        sensorPos (1, 3) double {mustBeFinite}
        sensorKind (1, 1) string
        sensorMeta (1, 1) struct
        env (1, 1) struct
        target (1, 1) struct = struct()
    end

    %% 1. Geometry — slant range, radial velocity, elevation angle
    delta = detPos - sensorPos;
    rangeM = norm(delta);
    if rangeM < 1
        unitR = [1 0 0];
    else
        unitR = delta / rangeM;
    end

    if isfield(target, 'Velocity') && numel(target.Velocity) == 3
        vRadial = dot(target.Velocity(:)', unitR);
    else
        vRadial = NaN;
    end

    % Elevation angle in degrees (NED z-axis is DOWN, so elevation up is -z)
    horiz = hypot(delta(1), delta(2));
    elDeg = atan2d(-delta(3), max(horiz, 1e-3));

    %% 2. Target physical properties
    if isfield(target, 'rcs_dbsm') && ~isempty(target.rcs_dbsm)
        rcsDbsm = double(target.rcs_dbsm);
    else
        rcsDbsm = 0;   % isotropic 0 dBsm fallback
    end

    %% 3. Sensor frequency
    fcHz = 2.8e9;
    if isfield(sensorMeta, 'frequency') && ~isempty(sensorMeta.frequency)
        fcHz = double(sensorMeta.frequency);
    elseif isfield(sensorMeta, 'frequency_hz') && ~isempty(sensorMeta.frequency_hz)
        fcHz = double(sensorMeta.frequency_hz);
    end

    %% 4. Environmental scalars
    rain = 0; fog = 0; snow = 0; ice = 0;
    if isfield(env, 'rain_rate_mmhr');  rain = double(env.rain_rate_mmhr); end
    if isfield(env, 'fog_density');     fog  = double(env.fog_density);    end
    if isfield(env, 'snow_mmhr');       snow = double(env.snow_mmhr);      end
    if isfield(env, 'ice_severity');    ice  = double(env.ice_severity);   end
    % Allow legacy "rain_rate" doubling as snow / fog when degradation type
    % indicates (back-compat with config.degradation block)
    if isfield(env, 'weather_type') && rain > 0
        switch lower(string(env.weather_type))
            case "snow"; snow = rain; rain = 0;
            case "fog";  fog  = rain; rain = 0;
            case "icing"; ice = rain; rain = 0;
        end
    end

    %% 5. Terrain id (categorical → integer)
    terrainId = 0;
    if isfield(env, 'terrain_type')
        terrainStr = lower(string(env.terrain_type));
        switch terrainStr
            case "water";    terrainId = 1;
            case "rural";    terrainId = 2;
            case "urban";    terrainId = 3;
            case "mountain"; terrainId = 4;
            case "desert";   terrainId = 5;
            otherwise;       terrainId = 0;
        end
    end

    %% 6. Pack
    if isnan(vRadial); vRadialOut = 0; else; vRadialOut = vRadial; end
    zeta = [rangeM, vRadialOut, rcsDbsm, rain, fog, snow, ice, fcHz, elDeg, double(terrainId)];

    info = struct( ...
        'range_m',      rangeM, ...
        'v_radial_mps', vRadial, ...
        'el_deg',       elDeg, ...
        'rcs_dbsm',     rcsDbsm, ...
        'fc_hz',        fcHz, ...
        'rain_mmhr',    rain, ...
        'fog_density',  fog, ...
        'snow_mmhr',    snow, ...
        'ice_severity', ice, ...
        'terrain_id',   terrainId, ...
        'sensor_kind',  char(sensorKind));
end
