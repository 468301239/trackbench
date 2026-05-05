function [pd, R, components] = ecdPhysicsModel(zeta, sensorKind, opts)
%ecdPhysicsModel  Closed-form physics prior for the ECD module of C²F-LMB.
%
%  Given a per-detection feature vector zeta (see extractECDFeatures) and
%  sensor kind ('radar' or 'ir'), returns:
%      pd          : detection probability ∈ [floor, max]
%      R           : measurement-noise covariance multiplier (scalar)
%      components  : struct exposing each multiplicative term so the residual
%                    learner Δ_θ can be supervised on the physics prior.
%
%  This implements the analytical baseline in Section 2.2 of
%  docs/c2f_lmb_algorithm.md. It re-uses physics already validated in
%  trackbench:
%      - ITU-R P.838-3 rain attenuation (rainpl-equivalent, two-way)
%      - Doppler/MTI fade with MDV = λ·PRF/4
%      - R^4 RCS scaling with Pd_floor for sidelobe leakage
%      - Koschmieder visibility law for IR/fog
%      - Antenna icing antenna-gain loss
%
%  The output is the SAME hybrid prior the residual MLP multiplies in:
%      Pd = clip( Pd_phys * exp(Δ_θ(zeta)), floor, max )
%
%  USAGE
%    zeta = trackbench.fusion.extractECDFeatures(det, sensorMeta, env, target);
%    [pd, R, comp] = trackbench.fusion.ecdPhysicsModel(zeta, 'radar');
%
%  INPUTS
%    zeta        : 1×10 feature vector from extractECDFeatures
%                  [R, vR, sigma_dbsm, rain, fog, snow, ice, fc, el_deg, terrain_id]
%    sensorKind  : 'radar' | 'ir'
%    opts        : (optional) struct overriding constants
%                    .pd0          (default 0.9)
%                    .pd_floor     (default 0.05)
%                    .pd_max       (default 0.99)
%                    .snr_margin   (default 12 dB)
%                    .prf          (default 1000 Hz)
%                    .ref_range    (default 30000 m)
%                    .ref_rcs_dbsm (default 0)
%                    .alpha_ice    (default 0.05)
%
%  OUTPUTS
%    pd          : scalar in [pd_floor, pd_max]
%    R           : scalar multiplier (>=1) on baseline measurement noise
%    components  : struct(rain_pd, doppler_pd, rcs_pd, fog_pd, ice_pd, …)
%
%  See also: trackbench.fusion.extractECDFeatures,
%            trackbench.environment.applyRainDegradation,
%            trackbench.environment.applyDopplerFade,
%            trackbench.environment.applyRCSFilter

    arguments
        zeta (1, 10) double {mustBeFinite}
        sensorKind (1, 1) string
        opts.pd0 (1, 1) double = 0.9
        opts.pd_floor (1, 1) double = 0.05
        opts.pd_max (1, 1) double = 0.99
        opts.snr_margin (1, 1) double = 12
        opts.prf (1, 1) double = 1000
        opts.ref_range (1, 1) double = 30000
        opts.ref_rcs_dbsm (1, 1) double = 0
        opts.alpha_ice (1, 1) double = 0.05
        opts.beta_rcs (1, 1) double = 0.5
    end

    rangeM    = max(zeta(1), 1);
    vRadial   = zeta(2);
    rcsDbsm   = zeta(3);
    rainMmHr  = max(zeta(4), 0);
    fogDens   = max(zeta(5), 0);
    snowMmHr  = max(zeta(6), 0);
    iceSev    = max(zeta(7), 0);
    fcHz      = max(zeta(8), 1e6);
    % zeta(9) = el_deg, zeta(10) = terrain_id — physics-prior agnostic to these
    % (they're inputs to the LEARNED residual Δ_θ).

    components = struct();

    switch lower(sensorKind)
        case "radar"
            % --- Rain two-way attenuation, ITU-R P.838-3 (closed form fallback) ---
            % gamma_R [dB/km] ≈ k * r^a, polarisation-averaged horiz coefficients
            % Approximate k, a using empirical log-frequency fit (sufficient for
            % a physics PRIOR; learned residual covers the gap)
            fcGHz = fcHz / 1e9;
            kRain = 1e-4 * fcGHz^2.42;       % S-band: ~5e-4, X-band: ~5e-2
            aRain = 1.075 - 0.06 * log10(max(fcGHz, 1));
            gammaRkm = 0;
            if rainMmHr > 0
                gammaRkm = kRain * rainMmHr^aRain;
            end
            % Snow ≈ 25% of equivalent liquid precipitation (Gunn & East 1954)
            if snowMmHr > 0
                gammaRkm = gammaRkm + 0.25 * kRain * snowMmHr^aRain;
            end
            twoWay_dB = 2 * gammaRkm * (rangeM / 1000);
            rainPd = 10^(-twoWay_dB / opts.snr_margin);
            components.rain_pd = rainPd;

            % --- Doppler / MTI fade ---
            cLight = 299792458;
            lambda = cLight / fcHz;
            mdv = lambda * opts.prf / 4;
            absVr = abs(vRadial);
            if absVr >= mdv
                dopplerPd = 1;
            else
                dopplerPd = max(absVr / mdv, 0.05);
            end
            components.doppler_pd = dopplerPd;

            % --- R^4 RCS scaling (partial) ---
            sigmaLin = 10^(rcsDbsm / 10);
            sigmaRefLin = 10^(opts.ref_rcs_dbsm / 10);
            rcsPd = (sigmaLin / sigmaRefLin) * (opts.ref_range / rangeM)^(4 * opts.beta_rcs);
            rcsPd = max(min(rcsPd, 1), opts.pd_floor);
            components.rcs_pd = rcsPd;

            % --- Antenna icing ---
            iceLossDb = 1 + 5 * min(iceSev / 30, 1);
            icePd = 10^(-iceLossDb / opts.snr_margin);
            components.ice_pd = icePd;

            % --- Compose ---
            pdPhys = opts.pd0 * rainPd * dopplerPd * rcsPd * icePd;

            % --- Measurement-noise multiplier ---
            % Rain wet-radome + ice-induced noise floor
            rNoise = 1 + 0.3 * (rainMmHr / 16) + 0.6 * (iceSev / 15);
            rNoise = max(rNoise, 1);

        case "ir"
            % --- Fog visibility (Koschmieder) ---
            visKm = 8 / (1 + 0.5 * fogDens);
            visM = max(visKm * 1000, 100);
            fogPd = exp(-3 * rangeM / visM);
            components.fog_pd = fogPd;

            % --- Icing on IR window ---
            iceLoss = min(0.5, 0.02 * iceSev);
            icePd = max(opts.pd_floor, 1 - iceLoss);
            components.ice_pd = icePd;

            % --- IR sees thermal contrast: weak RCS dependence; map by linear scale ---
            rcsPd = max(min((rcsDbsm + 30) / 60, 1), opts.pd_floor);
            components.rcs_pd = rcsPd;

            % rain/snow: IR does not see RF attenuation; small visual scattering
            scatterPd = max(opts.pd_floor, 1 - 0.005 * (rainMmHr + snowMmHr));
            components.scatter_pd = scatterPd;

            % --- Compose ---
            pdPhys = opts.pd0 * fogPd * icePd * rcsPd * scatterPd;

            % --- Noise multiplier ---
            rNoise = 1 + 1.5 * (fogDens / 15) + 0.3 * (iceSev / 15);
            rNoise = max(rNoise, 1);

        otherwise
            error('ecdPhysicsModel:badKind', ...
                'sensorKind must be "radar" or "ir", got "%s"', sensorKind);
    end

    pd = max(min(pdPhys, opts.pd_max), opts.pd_floor);
    R  = rNoise;
    components.pd_phys = pdPhys;
    components.pd_clipped = pd;
    components.R_multiplier = R;
end
